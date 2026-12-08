# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""lithocam studio: one window for stone CAM and robot programming.

Layout (work tree and objects browser, machining operation toolbars, 3D view, robot panel, output tabs):

  toolbars   Station (open, save, part, tools, views, teach, simulate, post) and Machining (setup and one
             drop-down per operation category, generate, stock check, cut stock, process check)
  left       Work tree: station > robot > tools, work frame > part, stock, programs > steps (drag to reorder,
             drop palette items to insert); below it the Objects browser: Operations palette and Tool library
  centre     3D cell view with a simulation bar
  right      Robot panel (joints, TCP, Cartesian jog in base / tool / work frame, teach) and Properties of the
             selected step (tool drop-down filtered by the operation)
  bottom     Log and posted program

Run:  python -m lithocam.studio
"""
from __future__ import annotations

import math
import sys
import traceback
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from PySide6.QtCore import QMimeData, QObject, QSize, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QAction, QActionGroup, QBrush, QColor, QFont, QIcon, QKeySequence, QPainter, QPixmap
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox,
                               QDockWidget, QDoubleSpinBox, QFileDialog, QFormLayout, QGridLayout, QHBoxLayout, QHeaderView, QLabel, QLineEdit,
                               QListWidget, QListWidgetItem, QMainWindow, QMenu, QMessageBox, QPlainTextEdit,
                               QGroupBox, QPushButton, QScrollArea, QSlider, QSpinBox, QStatusBar, QStyle, QTableWidget,
                               QTableWidgetItem, QTabWidget,
                               QToolBar, QToolBox, QToolButton, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)

from .. import controller, post, posts_compat, ur_meshes
from . import cam, catalog, program, spindles
from . import progress_events as PE
from . import theme
from . import states as SM
from .core import lc
from .progress_ui import offscreen_guard  # noqa: F401 - used as app.offscreen_guard
from .kinematics import matrix_rpy, rpy_matrix
from .view3d import CellView, link_meshes

MIME = "application/x-lithocam-step"
ROLE = Qt.UserRole

# messages (not typed issues) the Issues list still shows as "Check" rows
CHECK_KEYS = ("unreachable", "collid", "did not", "uncut", "out of reach", "no feed", "missing", "faces down",
              "left uncut", "exceeds")


def issue_rows(ex) -> List[tuple]:
    """Rows of the Issues list for an expansion: (severity, text, 0-based step or None). Every typed issue and
    error first (program.Expansion.issues: a failed generator is an error on its step, GEN_FAILED), then the
    unreachable count, then the other messages that name a problem ("Check")."""
    rows = []
    shown = set()
    if ex is None:                       # nothing generated yet: only the model rows are shown (Studio._show_issues)
        return rows
    for i in getattr(ex, "issues", []):
        head = {"error": "Error", "warning": "Warning"}.get(i.severity, "Info")
        rows.append((i.severity, "{:<9} {}{}".format(head, "[{}] ".format(i.code) if i.code not in
                                                     ("ERROR", "WARNING") else "", i.message), i.step))
        shown.add(i.message)
    if ex.unreachable:
        rows.append(("check", "Check     {} robot samples are unreachable or colliding (red in the toolpath)".format(
            ex.unreachable), None))
    for m in ex.messages:
        if m in shown or m.startswith("ERROR") or m.startswith("WARNING"):
            continue
        if any(k in m for k in CHECK_KEYS):
            rows.append(("check", "Check     " + m, program._step_of(m)))
    return rows


# ---------------------------------------------------------------- icons drawn here (no third-party artwork)
def glyph_icon(text: str, colour: str, size: int = 40, status: str = "done") -> QIcon:
    pm = QPixmap(size, size)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    c = QColor(colour)
    if status == "planned":
        c = c.lighter(150)
        c.setAlpha(150)
    p.setBrush(c)
    p.setPen(Qt.NoPen)
    p.drawRoundedRect(2, 2, size - 4, size - 4, 8, 8)
    p.setPen(QColor(theme.c("badge_letter")))
    f = QFont("Segoe UI", int(size * (0.36 if len(text) <= 2 else 0.26)))
    f.setBold(True)
    p.setFont(f)
    p.drawText(pm.rect(), Qt.AlignCenter, text)
    if status != "done":   # corner dot: partial = amber, planned = grey
        p.setBrush(QColor(theme.c("badge_partial")) if status == "partial" else QColor(theme.c("badge_planned")))
        p.drawEllipse(size - 13, 3, 9, 9)
    p.end()
    return QIcon(pm)


def step_icon(spec: catalog.StepSpec) -> QIcon:
    return glyph_icon(spec.glyph, theme.category(spec.category), 40, spec.status)


# ---------------------------------------------------------------- palette (drag source)
class PaletteList(QListWidget):
    def __init__(self, specs: List[catalog.StepSpec]):
        super().__init__()
        self.setViewMode(QListWidget.IconMode)
        self.setIconSize(QSize(36, 36))
        self.setGridSize(QSize(92, 74))
        self.setResizeMode(QListWidget.Adjust)
        self.setWordWrap(True)
        self.setDragEnabled(True)
        self.setMovement(QListWidget.Static)
        for s in specs:
            it = QListWidgetItem(step_icon(s), s.label)
            it.setData(ROLE, s.id)
            it.setToolTip("{} ({}){}{}".format(s.label, s.status, "\ntools: " + s.tool_family if s.tool_family else "",
                                                "\n" + s.doc if s.doc else ""))
            self.addItem(it)

    def mimeData(self, items):
        md = QMimeData()
        md.setData(MIME, ",".join(i.data(ROLE) for i in items).encode())
        return md


# ---------------------------------------------------------------- work tree
class WorkTree(QTreeWidget):
    changed = Signal()
    request_add = Signal(str, object)   # step id, insert-after item (or program item)

    def __init__(self):
        super().__init__()
        self.setHeaderHidden(True)
        self.setDragEnabled(True)
        self.setAcceptDrops(True)
        self.setDropIndicatorShown(True)
        self.setDragDropMode(QAbstractItemView.DragDrop)
        self.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.setIconSize(QSize(20, 20))

    def mimeTypes(self):
        return [MIME, "application/x-qabstractitemmodeldatalist"]

    def _target(self, pos):
        it = self.itemAt(pos)
        while it is not None and it.data(0, ROLE) is None and it.data(0, ROLE + 1) != "program":
            it = it.parent()
        return it

    def dragEnterEvent(self, e):
        e.acceptProposedAction()

    def dragMoveEvent(self, e):
        t = self._target(e.position().toPoint())
        if t is not None:
            e.acceptProposedAction()
        else:
            e.ignore()

    def dropEvent(self, e):
        t = self._target(e.position().toPoint())
        if t is None:
            e.ignore()
            return
        if e.mimeData().hasFormat(MIME):
            for sid in bytes(e.mimeData().data(MIME)).decode().split(","):
                self.request_add.emit(sid, t)
            e.acceptProposedAction()
            return
        # internal move of step items: before the target step, or at the end of a program
        moving = [i for i in self.selectedItems() if isinstance(i.data(0, ROLE), program.Step)]
        if not moving or t in moving:
            e.ignore()
            return
        for it in moving:
            it.parent().removeChild(it)
        if t.data(0, ROLE + 1) == "program":
            for it in moving:
                t.addChild(it)
        else:
            par = t.parent()
            idx = par.indexOfChild(t)
            for k, it in enumerate(moving):
                par.insertChild(idx + k, it)
        e.setDropAction(Qt.IgnoreAction)
        e.accept()
        self.changed.emit()


# ---------------------------------------------------------------- tool library panel
def narrow_combos(widget, chars: int = 12) -> None:
    """The choice boxes of a docked panel take the width of `chars` characters, not of their longest item: a long
    tool kind or material is cut with "..." in the closed box and shown whole in its list. The panel then fits a
    narrow dock in the system font."""
    for cb in widget.findChildren(QComboBox):
        if cb.minimumContentsLength() > 0:            # a panel chose its own length
            continue
        cb.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        cb.setMinimumContentsLength(chars)


class CurrentWidthCombo(QComboBox):
    """A choice box as wide as its CURRENT item (the Post language beside Post): a plain box takes the width of its
    longest item, a plug-in post name, and pushed the reasons beside Post behind the toolbar's overflow arrow at
    1366 x 768 in the system font. The list it opens is as wide as its longest item, so every name shows whole."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.currentIndexChanged.connect(lambda *_: self.updateGeometry())

    def _width_for(self, text: str) -> int:
        from PySide6.QtWidgets import QStyleOptionComboBox
        opt = QStyleOptionComboBox()
        self.initStyleOption(opt)
        inner = self.fontMetrics().horizontalAdvance(text or "M" * 6) + 4
        size = self.style().sizeFromContents(QStyle.CT_ComboBox, opt, QSize(inner, self.fontMetrics().height()),
                                             self)
        return size.width()

    def sizeHint(self):
        h = super().sizeHint()
        return QSize(self._width_for(self.currentText()), h.height())

    def minimumSizeHint(self):
        return self.sizeHint()

    def showPopup(self):
        widest = max((self.fontMetrics().horizontalAdvance(self.itemText(i)) for i in range(self.count())),
                     default=0)
        self.view().setMinimumWidth(widest + 40)
        super().showPopup()


class OutputTabs(QTabWidget):
    """The tabs of the Output dock under the 3D view. Only the tab shown holds the dock's minimum width: a hidden
    tab keeps the layout of the last width it had (the Time panel's bars and table side by side) and held a window
    made 1366 x 768 at 1386 px (UI skills test F2, 2026-12-05). A tab fits its own width when it is shown."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._held = []                  # the pages whose width policy this widget set: (page, its own policy)
        self.currentChanged.connect(lambda *_: self._only_shown_holds())

    # the long titles and their short forms: when the tabs do not fit the dock's width the short forms are shown and
    # the tab's tooltip has the long one, so no tab hides behind the scroll arrows (UI journeys D11, 2026-12-05: Time
    # was out of view at 1366 x 768)
    SHORT = {"Joint trajectory": "Joints", "Posted program": "Posted"}

    def _fit_titles(self) -> None:
        bar = self.tabBar()
        fm = bar.fontMetrics()
        full = []
        for i in range(self.count()):
            t = self.tabText(i)
            full.append(next((k for k, v in self.SHORT.items() if t == v and self.tabToolTip(i) == k), t))
        need = sum(bar.tabSizeHint(i).width() - fm.horizontalAdvance(self.tabText(i)) + fm.horizontalAdvance(full[i])
                   for i in range(self.count()))
        short = need > self.width() - 4
        for i, long in enumerate(full):
            want = self.SHORT.get(long, long) if short else long
            if self.tabText(i) != want:
                self.setTabText(i, want)
                self.setTabToolTip(i, long if want != long else "")

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._fit_titles()

    def tabInserted(self, index):
        super().tabInserted(index)
        self._only_shown_holds()
        self._fit_titles()

    def tabRemoved(self, index):
        super().tabRemoved(index)
        self._only_shown_holds()

    def _only_shown_holds(self) -> None:
        from PySide6.QtWidgets import QSizePolicy
        pages = [self.widget(i) for i in range(self.count())]
        cur = self.currentWidget()
        keep = []
        for page, own in self._held:                 # back to its own policy: shown, or no longer a tab
            if page is cur or page not in pages:
                if page is cur and callable(getattr(page, "fit", None)) and self.width() > 0:
                    page.fit(self.width())           # fit to current width before restoring its width policy
                pol = page.sizePolicy()
                pol.setHorizontalPolicy(own)
                page.setSizePolicy(pol)
            else:
                keep.append((page, own))
        self._held = keep
        held = [p for p, _ in keep]
        for page in pages:
            if page is not cur and page not in held:
                pol = page.sizePolicy()
                self._held.append((page, pol.horizontalPolicy()))
                pol.setHorizontalPolicy(QSizePolicy.Ignored)
                page.setSizePolicy(pol)
        self.updateGeometry()


class FitScroll(QScrollArea):
    """A dock's scroll area at least as wide as its page wants (and MIN_WIDTH): the page never scrolls sideways.
    The Station page asks 366 px; at 360 its cable fields were cut at 1366 x 768 (UI skills test F2, 2026-12-05)."""
    MIN_WIDTH = 360

    def eventFilter(self, o, e):
        from PySide6.QtCore import QEvent
        if o is self.widget() and e.type() == QEvent.LayoutRequest:
            self.updateGeometry()                    # a new page (another step): its width counts
        return super().eventFilter(o, e)

    def minimumSizeHint(self):
        s = super().minimumSizeHint()
        w = self.widget()
        need = self.MIN_WIDTH
        if w is not None:
            need = max(need, w.minimumSizeHint().width() + self.verticalScrollBar().sizeHint().width()
                       + 2 * self.frameWidth())
        return QSize(need, s.height())


class _ClickFilter(QObject):
    """Calls `fn` on a left click (press and release) on the watched label, unless the user selected its text."""

    def __init__(self, fn, parent=None):
        super().__init__(parent)
        self.fn = fn

    def eventFilter(self, o, e):
        from PySide6.QtCore import QEvent
        if e.type() == QEvent.MouseButtonRelease and e.button() == Qt.LeftButton and \
                not (hasattr(o, "hasSelectedText") and o.hasSelectedText()):
            QTimer.singleShot(0, self._run)
        return False

    def _run(self):
        try:
            self.fn()
        except RuntimeError:          # the window is closing
            pass


class _RefitOnResize(QObject):
    """Calls `fn` once the event loop is back after a watched widget was resized or moved."""

    def __init__(self, fn, parent=None):
        super().__init__(parent)
        self.fn = fn
        self._due = False

    def eventFilter(self, o, e):
        from PySide6.QtCore import QEvent
        if e.type() in (QEvent.Resize, QEvent.Move) and not self._due:
            self._due = True
            QTimer.singleShot(0, self._run)
        return False

    def _run(self):
        self._due = False
        try:
            self.fn()
        except RuntimeError:          # the window is closing
            pass


class ObjectsScroll(FitScroll):
    """The Objects dock's scroll area: at least `base` px (Studio._fit_left_column) and as wide as the tab shown
    wants, up to `cap`; beyond the cap a tab scrolls sideways (the window still fits 1366 x 768). Before, the minimum
    was fixed when the window was built and a tab that grew by 1 px after Generate showed a horizontal scroll bar
    (UI journeys D10, 2026-12-05)."""
    base, cap = 0, 10 ** 6

    def minimumSizeHint(self):
        s = QScrollArea.minimumSizeHint(self)
        w = self.widget()
        need = self.base
        if w is not None:
            want = w.minimumSizeHint().width() + self.verticalScrollBar().sizeHint().width() + 2 * self.frameWidth()
            need = max(need, min(want, self.cap))
        return QSize(need, s.height())


class ToolPanel(QWidget):
    assign = Signal(str)

    def __init__(self):
        super().__init__()
        self.tools: List = []
        v = QVBoxLayout(self)
        f = QGridLayout()
        self.domain = QComboBox()
        self.domain.addItems(["all", "stone", "wood", "both"])
        self.kind = QComboBox()
        self.kind.addItem("all kinds", None)
        for k in lc.all_tool_kinds():
            self.kind.addItem(lc.tool_kind_label(k), k)
        self.op = QComboBox()
        self.op.addItem("all operations", "")
        for o in lc.tool_operation_names():
            self.op.addItem(o, o)
        self.cutter_only = QCheckBox("drop-cutter model only")
        f.addWidget(QLabel("Domain"), 0, 0)
        f.addWidget(self.domain, 0, 1)
        f.addWidget(QLabel("Kind"), 1, 0)
        f.addWidget(self.kind, 1, 1)
        f.addWidget(QLabel("Operation"), 2, 0)
        f.addWidget(self.op, 2, 1)
        f.addWidget(self.cutter_only, 3, 1)
        v.addLayout(f)
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["id", "name", "kind", "D mm", "model"])
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        v.addWidget(self.table, 1)
        self.detail = QLabel()
        self.detail.setWordWrap(True)
        self.detail.setTextInteractionFlags(Qt.TextSelectableByMouse)
        v.addWidget(self.detail)
        h = QHBoxLayout()
        self.btn_assign = QPushButton("Use for selected step")
        self.btn_load = QPushButton("Load CSV")
        self.btn_save = QPushButton("Save CSV")
        for b in (self.btn_assign, self.btn_load, self.btn_save):
            h.addWidget(b)
        v.addLayout(h)
        for w in (self.domain, self.kind, self.op):
            w.currentIndexChanged.connect(self.refresh)
        self.cutter_only.toggled.connect(self.refresh)
        self.table.itemSelectionChanged.connect(self._show)
        self.btn_assign.clicked.connect(lambda: self.current() and self.assign.emit(self.current().id))
        self.table.doubleClicked.connect(lambda *_: self.current() and self.assign.emit(self.current().id))
        narrow_combos(self)

    def set_tools(self, tools):
        self.tools = list(tools)
        self.refresh()

    def visible(self):
        out = []
        dom, kind, op = self.domain.currentText(), self.kind.currentData(), self.op.currentData()
        for t in self.tools:
            d = lc.tool_kind_domain(t.kind)
            if dom != "all" and d != dom and not (d == "both" and dom in ("stone", "wood")):
                continue
            if kind is not None and t.kind != kind:
                continue
            if op and op not in lc.tool_operations(t.kind):
                continue
            if self.cutter_only.isChecked() and not lc.has_cutter(t):
                continue
            out.append(t)
        return out

    def refresh(self):
        vis = self.visible()
        self.table.setRowCount(len(vis))
        for r, t in enumerate(vis):
            model = "yes" if lc.has_cutter(t) else lc.tool_kind_envelope(t.kind)
            for c, val in enumerate([t.id, t.name, lc.tool_kind_name(t.kind), "{:g}".format(t.diameter), model]):
                it = QTableWidgetItem(val)
                it.setData(ROLE, t.id)
                self.table.setItem(r, c, it)

    def current(self):
        rows = self.table.selectionModel().selectedRows() if self.table.selectionModel() else []
        if not rows:
            return None
        tid = self.table.item(rows[0].row(), 0).data(ROLE)
        return next((t for t in self.tools if t.id == tid), None)

    def _show(self):
        t = self.current()
        if t is None:
            return
        bits = ["<b>{}</b> {}".format(t.id, t.name), "{} ({}, {})".format(lc.tool_kind_label(t.kind),
                                                                         lc.tool_kind_domain(t.kind),
                                                                         lc.tool_kind_envelope(t.kind))]
        for k in ("material", "bond", "grit", "profile", "helix", "point", "thread"):
            if getattr(t, k):
                bits.append("{}: {}".format(k, getattr(t, k)))
        for k in ("diameter", "corner_radius", "tip_angle", "taper_angle", "flute_length", "neck_diameter",
                  "pilot_diameter", "bore_diameter", "segment_height", "kerf", "length", "stickout", "spindle_rpm",
                  "feed"):
            v = getattr(t, k)
            if v:
                bits.append("{} {:g}".format(k, v))
        bits.append("operations: " + ", ".join(lc.tool_operations(t.kind)))
        bits.append("drop-cutter: " + ("yes" if lc.has_cutter(t) else "no"))
        bits.append("source: " + t.source)
        self.detail.setText("<br>".join(bits))


# ---------------------------------------------------------------- robot panel
class RobotPanel(QWidget):
    moved = Signal(object)          # joint vector (rad)
    teach = Signal(str)             # "movej" or "movel"
    save_target = Signal()
    robot_changed = Signal(str)
    spindle_changed = Signal(str)

    STEPS_MM = [0.1, 1.0, 5.0, 10.0, 50.0, 100.0]
    STEPS_DEG = [0.5, 1.0, 5.0, 15.0, 45.0]

    def __init__(self):
        super().__init__()
        self.robot = None
        self.q = np.zeros(6)
        self.work = np.eye(4)
        self._busy = False
        v = QVBoxLayout(self)
        top = QHBoxLayout()
        self.combo = QComboBox()
        for k, (label, _, _) in program.ROBOTS.items():
            self.combo.addItem(label, k)
        top.addWidget(QLabel("Robot"))
        top.addWidget(self.combo, 1)
        v.addLayout(top)
        self.combo.currentIndexChanged.connect(lambda *_: self.robot_changed.emit(self.combo.currentData()))
        sp = QHBoxLayout()
        self.spindle = QComboBox()
        for k, s in spindles.PRESETS.items():
            self.spindle.addItem(s.name, k)
        self.spindle.currentIndexChanged.connect(lambda *_: self.spindle_changed.emit(self.spindle.currentData()))
        sp.addWidget(QLabel("Spindle"))
        sp.addWidget(self.spindle, 1)
        v.addLayout(sp)
        # joints
        g = QGridLayout()
        self.sliders, self.spins = [], []
        for i in range(6):
            s = QSlider(Qt.Horizontal)
            sp = QDoubleSpinBox()
            sp.setDecimals(2)
            sp.setSuffix(" deg")
            sp.setSingleStep(1.0)
            g.addWidget(QLabel("J{}".format(i + 1)), i, 0)
            g.addWidget(s, i, 1)
            g.addWidget(sp, i, 2)
            s.valueChanged.connect(lambda val, k=i: self._joint_from_slider(k, val))
            sp.valueChanged.connect(lambda val, k=i: self._joint_from_spin(k, val))
            self.sliders.append(s)
            self.spins.append(sp)
        box = QWidget()
        box.setLayout(g)
        v.addWidget(QLabel("<b>Joint jog</b>"))
        v.addWidget(box)
        # TCP
        v.addWidget(QLabel("<b>TCP</b> in the robot base (mm, roll-pitch-yaw deg)"))
        tg = QGridLayout()
        self.pose = []
        for i, n in enumerate(["X", "Y", "Z", "Rx", "Ry", "Rz"]):
            sp = QDoubleSpinBox()
            sp.setRange(-100000, 100000)
            sp.setDecimals(3 if i < 3 else 3)
            tg.addWidget(QLabel(n), i // 3 * 1, (i % 3) * 2)
            tg.addWidget(sp, i // 3 * 1, (i % 3) * 2 + 1)
            self.pose.append(sp)
        go = QPushButton("Move to pose")
        go.clicked.connect(self._go_pose)
        tg.addWidget(go, 2, 0, 1, 6)
        w = QWidget()
        w.setLayout(tg)
        v.addWidget(w)
        # Cartesian jog
        v.addWidget(QLabel("<b>Cartesian jog</b>"))
        cg = QGridLayout()
        self.frame = QComboBox()
        self.frame.addItems(["Base", "Tool", "Work"])
        self.lin_step = QComboBox()
        self.rot_step = QComboBox()
        for s in self.STEPS_MM:
            self.lin_step.addItem("{:g} mm".format(s), s)
        for s in self.STEPS_DEG:
            self.rot_step.addItem("{:g} deg".format(s), s)
        self.lin_step.setCurrentIndex(2)
        self.rot_step.setCurrentIndex(2)
        cg.addWidget(QLabel("Frame"), 0, 0)
        cg.addWidget(self.frame, 0, 1)
        cg.addWidget(self.lin_step, 0, 2)
        cg.addWidget(self.rot_step, 0, 3)
        for r, ax in enumerate(["X", "Y", "Z"]):
            for c, (sign, rot) in enumerate([(-1, False), (1, False), (-1, True), (1, True)]):
                b = QPushButton("{}{}{}".format("-" if sign < 0 else "+", "R" if rot else "", ax.lower() if rot else ax))
                b.setAutoRepeat(True)
                b.setAutoRepeatInterval(120)
                b.clicked.connect(lambda *_, a=r, s=sign, rr=rot: self._jog(a, s, rr))
                cg.addWidget(b, r + 1, c)
        w2 = QWidget()
        w2.setLayout(cg)
        v.addWidget(w2)
        self.info = QLabel()
        self.info.setWordWrap(True)
        v.addWidget(self.info)
        h = QHBoxLayout()
        for text, slot in (("Home", self._home), ("Save target", self.save_target.emit),
                           ("Teach MoveJ", lambda: self.teach.emit("movej")),
                           ("Teach MoveL", lambda: self.teach.emit("movel"))):
            b = QPushButton(text)
            b.clicked.connect(slot)
            h.addWidget(b)
        v.addLayout(h)
        self.jog_check = QCheckBox("Collision check while jogging")
        self.jog_check.setChecked(True)
        self.jog_check.setToolTip("One Tesseract check per joint, slider or jog change (throttled, in a worker "
                                  "thread), with the turntable at its angle: the robot turns red on contact")
        v.addWidget(self.jog_check)
        self.contact = QLabel("")
        self.contact.setWordWrap(True)
        v.addWidget(self.contact)
        note = QLabel("Jogging uses lithocam's IK; each jogged pose is checked for contact with the cell, the table "
                      "and the part (Tesseract, a discrete check of the pose, not of the motion between poses).")
        note.setWordWrap(True)
        theme.css(note, "color: {quiet}")
        v.addWidget(note)
        v.addStretch(1)

    def set_robot(self, robot, q):
        self.robot = robot
        self._busy = True
        for i in range(6):
            enabled = i < robot.dof
            self.sliders[i].setEnabled(enabled)
            self.spins[i].setEnabled(enabled)
            if enabled:
                lo, hi = math.degrees(robot.lower[i]), math.degrees(robot.upper[i])
                self.sliders[i].setRange(int(lo * 10), int(hi * 10))
                self.spins[i].setRange(lo, hi)
        self._busy = False
        self.set_q(q)

    def set_q(self, q, emit=True):
        self.q = np.asarray(q, dtype=float)
        self._busy = True
        for i, v in enumerate(self.q[:6]):
            self.sliders[i].setValue(int(round(math.degrees(v) * 10)))
            self.spins[i].setValue(math.degrees(v))
        T = self.robot.tcp(self.q)
        rpy = matrix_rpy(T[:3, :3])
        for i, v in enumerate(list(T[:3, 3] * 1000) + [math.degrees(a) for a in rpy]):
            self.pose[i].setValue(v)
        self._busy = False
        w = self.robot.manipulability(self.q)
        self.info.setText("Manipulability {:.4f}{}".format(w, "  (near a singularity)" if w < 2e-3 else ""))
        if emit:
            self.moved.emit(self.q)

    def _joint_from_slider(self, k, val):
        if self._busy:
            return
        q = self.q.copy()
        q[k] = math.radians(val / 10)
        self.set_q(q)

    def _joint_from_spin(self, k, val):
        if self._busy:
            return
        q = self.q.copy()
        q[k] = math.radians(val)
        self.set_q(q)

    def _go_pose(self):
        v = [s.value() for s in self.pose]
        T = np.eye(4)
        T[:3, :3] = rpy_matrix([math.radians(a) for a in v[3:]])
        T[:3, 3] = np.array(v[:3]) / 1000
        q, ok = program.solve_start(self.robot, T, self.q)
        if ok:
            self.set_q(q)
        else:
            self.info.setText("Pose out of reach")

    def _jog(self, axis, sign, rot):
        d = np.zeros(6)
        if rot:
            d[3 + axis] = sign * math.radians(self.rot_step.currentData())
        else:
            d[axis] = sign * self.lin_step.currentData() / 1000
        frame = self.frame.currentText().lower()
        if frame == "work":   # express the step in the work frame's axes, then jog in the base frame
            R = self.work[:3, :3]
            d = np.concatenate([R @ d[:3], R @ d[3:]])
            frame = "base"
        q, ok = self.robot.jog(self.q, d, frame)
        if ok:
            self.set_q(q)
        else:
            self.info.setText("Jog limit: out of reach or at a joint limit")

    def _home(self):
        self.set_q(np.asarray(program.HOME.get(self.combo.currentData(), [0.0] * self.robot.dof)))


# ---------------------------------------------------------------- properties
class WrapLabel(QLabel):
    """A word-wrapped label that asks its layout for the height its text needs at its width. A form layout gives a
    wrapped label the height of one line and cuts the rest; this label sets its minimum height on every resize."""

    def __init__(self, text: str = ""):
        super().__init__(text)
        self.setWordWrap(True)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        h = self.heightForWidth(self.width())
        if h > 0 and h != self.minimumHeight():
            self.setMinimumHeight(h)

    def hasHeightForWidth(self):
        # the form asks heightForWidth of a spanning row at a width other than the one it gives the row, and
        # placed the next row on the description's second line ("Name" over it). The height comes from the
        # minimum height set at the real width instead (resizeEvent)
        return False

    def sizeHint(self):
        s = super().sizeHint()
        return QSize(s.width(), max(self.minimumHeight(), self.fontMetrics().height()))


class Properties(QWidget):
    LABEL_ROW_MAX = 180                  # px: a longer field label goes on a line of its own above the field
    edited = Signal()
    teach_into = Signal(object, str)   # step, param key
    table_mode_changed = Signal(str)   # the station's table driven mode: operator, e1, io
    pick_selection = Signal(object)    # step: open the selection tool for this operation (studio.model_ui)

    def __init__(self):
        super().__init__()
        self.form = QFormLayout(self)
        # a long label (a unit with its explanation) goes above its field and wraps, so every field stays inside
        # the dock's width (a 409 px dock at 1366 x 768: the fields of a step were out of view to the right)
        self.form.setRowWrapPolicy(QFormLayout.WrapLongRows)
        self.step: Optional[program.Step] = None
        self.tools: List = []
        self.targets: List = []          # the station's named targets (list of dicts, shared)
        self.selections: List[str] = []  # names of the station's saved selections

    def restyle(self) -> None:
        """Write the page again (a change of the look: the page's texts carry colours). Nothing is edited."""
        shown = getattr(self, "_shown", None)
        if shown is None:
            return
        if shown[0] == "station":
            self.show_station(*shown[1:])
        else:
            self.show_step(shown[1])

    def show_step(self, step: Optional[program.Step]):
        while self.form.rowCount():
            self.form.removeRow(0)
        self._shown = ("step", step)
        self.step = step
        if step is None:
            return
        spec = step.spec
        title = QLabel("<b>{}</b> <span style='color:{}'>({}, {})</span>".format(spec.label, theme.c("quiet"),
                                                                                  spec.category,
                                                                                     spec.status))
        self.form.addRow(title)
        if spec.doc:
            self.form.addRow(WrapLabel(spec.doc))
        lab = QLineEdit(step.label)
        lab.setPlaceholderText(spec.label)
        lab.textChanged.connect(lambda t: self._set_label(t))
        self.form.addRow("Name", lab)
        if spec.tool_family and "tool" not in [p[0] for p in spec.params]:
            self._tool_row(spec, "tool", "Tool")
            it = self.form.itemAt(self.form.rowCount() - 1, QFormLayout.FieldRole)
            if it is not None and it.widget() is not None:
                it.widget().setProperty("param_key", "tool")
        for key, label, kind, default, unit in spec.params:
            val = step.params.get(key, default)
            if kind == "tool":
                self._tool_row(spec, key, label)
                it = self.form.itemAt(self.form.rowCount() - 1, QFormLayout.FieldRole)
                if it is not None and it.widget() is not None:
                    it.widget().setProperty("param_key", key)
                continue
            if kind == "float":
                w = QDoubleSpinBox()
                w.setRange(-1e6, 1e6)
                w.setDecimals(3)
                w.setValue(float(val))
                w.valueChanged.connect(lambda v, k=key: self._set(k, v))
            elif kind == "int":
                w = QSpinBox()
                w.setRange(-100000, 100000)
                w.setValue(int(val))
                w.valueChanged.connect(lambda v, k=key: self._set(k, v))
            elif kind == "bool":
                w = QCheckBox()
                w.setChecked(bool(val))
                w.toggled.connect(lambda v, k=key: self._set(k, v))
            elif kind.startswith("choice:"):
                w = QComboBox()
                w.addItems(kind[7:].split("|"))
                w.setCurrentText(str(val))
                w.currentTextChanged.connect(lambda v, k=key: self._set(k, v))
            elif kind == "target":
                w = QComboBox()
                w.addItem("(none: use the stored values)", "")
                for t in self.targets:
                    w.addItem(t["name"], t["name"])
                w.setCurrentIndex(max(w.findData(val or ""), 0))
                w.currentIndexChanged.connect(lambda *_, k=key, ww=w: self._set(k, ww.currentData()))
            elif kind == "selection":          # a saved selection by name, and the tool that makes one
                w = QWidget()
                h = QHBoxLayout(w)
                h.setContentsMargins(0, 0, 0, 0)
                cb = QComboBox()
                cb.addItem("(none: use the values above)", "")
                for n in self.selections:
                    cb.addItem(n, n)
                if val and cb.findData(val) < 0:
                    cb.addItem("{} (missing)".format(val), val)
                cb.setCurrentIndex(max(cb.findData(val or ""), 0))
                cb.currentIndexChanged.connect(lambda *_, k=key, ww=cb: self._set_selection(k, ww.currentData()))
                h.addWidget(cb, 1)
                b = QPushButton("Pick ...")
                b.setToolTip("Open the selection tool for this operation: only what it takes can be picked")
                b.clicked.connect(lambda *_: self.pick_selection.emit(self.step))
                h.addWidget(b)
            elif kind == "model":              # a second body of the model stack, as JSON
                import json as _json
                w = QLineEdit("" if val in (None, "") else _json.dumps(val))
                w.setPlaceholderText('{"source": {"kind": "box", "params": {"size": "50,50,50"}}}')
                w.editingFinished.connect(lambda k=key, ww=w: self._set_model(k, ww))
            elif kind in ("joints", "pose"):
                w = QWidget()
                h = QHBoxLayout(w)
                h.setContentsMargins(0, 0, 0, 0)
                txt = "not set"
                if val is not None and kind == "joints":
                    txt = ", ".join("{:.1f}".format(a) for a in val)
                elif val is not None:
                    T = np.asarray(val)
                    txt = "{:.1f}, {:.1f}, {:.1f} mm".format(*(T[:3, 3] * 1000))
                vals = QLabel(txt)
                vals.setWordWrap(True)          # six joint angles wrap at a narrow page, never cut (journeys 2026-12-05)
                vals.setToolTip(txt)
                h.addWidget(vals, 1)
                b = QPushButton("Teach current")
                b.clicked.connect(lambda *_, k=key: self.teach_into.emit(self.step, k))
                h.addWidget(b)
            else:
                w = QLineEdit(str(val))
                w.textChanged.connect(lambda v, k=key: self._set(k, v))
            text = "{}{}".format(label, " ({})".format(unit) if unit else "")
            long_label = QLabel(text).fontMetrics().horizontalAdvance(text) > self.LABEL_ROW_MAX
            lb = WrapLabel(text) if long_label else QLabel(text)
            lb.setBuddy(w)
            w.setProperty("param_key", key)     # a jump from the problem list finds the field by its key
            if long_label:
                # a long label (a unit with its explanation) on a line of its own above its field, wrapped: a
                # wrapped label beside its field is cut at the field's height, and a long one pushes the field out
                self.form.addRow(lb)
                self.form.addRow(w)
            else:
                self.form.addRow(lb, w)
        narrow_combos(self, 16)                 # a long tool name never holds the form wider than the dock

    def focus_field(self, key: str = "", label: str = "", name: str = "", button: str = ""):
        """Put the keyboard focus on one control of the form shown and scroll it into view: a step's parameter
        by its key, a row by the start of its label, a control by its object name, or a button by its text.
        Returns the control, or None when the form has no such control."""
        from PySide6.QtCore import QCoreApplication, QEvent
        from PySide6.QtWidgets import QAbstractButton, QScrollArea
        # a form just built shows its fields on the next round of events (a queued call): deliver it first, a
        # hidden field takes no focus
        QCoreApplication.sendPostedEvents(None, QEvent.MetaCall)
        target = None
        if key:
            target = next((x for x in self.findChildren(QWidget) if x.property("param_key") == key), None)
        if target is None and label:
            for r in range(self.form.rowCount()):
                lab = self.form.itemAt(r, QFormLayout.LabelRole)
                fld = self.form.itemAt(r, QFormLayout.FieldRole)
                if lab is not None and fld is not None and lab.widget() is not None and fld.widget() is not None \
                        and lab.widget().text().startswith(label):
                    target = fld.widget()
                    break
        if target is None and name:
            target = self.findChild(QWidget, name)
        if target is None and button:
            target = next((b for b in self.findChildren(QAbstractButton) if b.text() == button), None)
        if target is None:
            return None
        focus = target
        if focus.focusPolicy() == Qt.NoFocus:                # a row of several controls: its first one
            focus = next((c for c in target.findChildren(QWidget) if c.focusPolicy() != Qt.NoFocus), target)
        focus.setFocus(Qt.OtherFocusReason)
        p = self.parentWidget()
        while p is not None and not isinstance(p, QScrollArea):
            p = p.parentWidget()
        if p is not None:
            p.ensureWidgetVisible(focus)
        return focus

    def show_station(self, st, on_change, app=None):
        """Station settings that change the posted program: work frame, material, robot factor, tool length,
        rapid speed, turntable."""
        while self.form.rowCount():
            self.form.removeRow(0)
        self._shown = ("station", st, on_change, app)
        self.step = None
        self.form.addRow(QLabel("<b>Station</b> <span style='color:" + theme.c("quiet") + "'>(settings that change the posted "
                                "program)</span>"))

        def spin(val, lo, hi, dec, cb, suffix=""):
            w = QDoubleSpinBox()
            w.setRange(lo, hi)
            w.setDecimals(dec)
            w.setValue(float(val))
            if suffix:
                w.setSuffix(suffix)
            w.valueChanged.connect(lambda v: (cb(v), on_change()))
            return w
        for k, axis in enumerate("xyz"):
            self.form.addRow("Work frame {} (m)".format(axis),
                             spin(st.work_xyz[k], -10, 10, 4, lambda v, k=k: st.work_xyz.__setitem__(k, v)))
        for k, axis in enumerate(("roll", "pitch", "yaw")):
            self.form.addRow("Work frame {} (deg)".format(axis),
                             spin(st.work_rpy[k], -360, 360, 2, lambda v, k=k: st.work_rpy.__setitem__(k, v)))
        from .. import cutting_data, materials
        mats = materials.available()
        have = {e.material for e in cutting_data.TABLE}
        mc = QComboBox()
        for n in mats:
            mc.addItem(n if n in have else n + "   (no cutting data)", n)
        if st.material not in mats:
            mc.addItem(st.material, st.material)
        mc.setCurrentIndex(max(0, mc.findData(st.material)))

        def mat_tip(name):
            try:
                return ("Cutting data (feeds, speeds, wire sawing rate) are looked up for this material.\n"
                        "Which quantities are sourced (lithocam.materials.report):\n" + materials.report([name]))
            except KeyError as e:
                return "No sourced row for '{}': {}".format(name, e)

        def pick_material(_):
            st.material = mc.currentData()
            mc.setToolTip(mat_tip(st.material))
            on_change()
        mc.setToolTip(mat_tip(st.material))
        mc.currentIndexChanged.connect(pick_material)
        self.form.addRow("Material", mc)
        self.form.addRow("Robot feed factor", spin(st.robot_factor, 0.01, 2.0, 2,
                                                   lambda v: setattr(st, "robot_factor", v)))
        self.form.addRow("Tool length override (mm, 0 = spindle + tool)",
                         spin(st.tool_length, 0, 2000, 1, lambda v: setattr(st, "tool_length", v)))
        self.form.addRow("Rapid speed near the stone (mm/s)",
                         spin(st.rapid_speed, 1, 2000, 1, lambda v: setattr(st, "rapid_speed", v)))
        from . import cable_ui
        self.cable = cable_ui.add_group(self, st, on_change)
        # collision check of a part made of convex pieces (reliefs, statues in pieces mode): distance-field
        # prefilter on (default) or the full Tesseract check on every pose (docs/COLLISION.md)
        from .planner import prefilter_setting
        pf = QCheckBox("distance-field prefilter (faster, same answers)")
        pf.setChecked(prefilter_setting(st))
        pf.setToolTip("Collision check of a relief or a statue in convex pieces: the part pair is skipped only where "
                      "a distance field proves clearance; every answer is Tesseract's. Off = the full Tesseract check "
                      "on every pose. LITHOCAM_COLLISION_FIELD=0 turns it off for every station.")

        def pick_pf(on):
            cp = dict(st.collision_part or {})
            if on:
                cp.pop("prefilter", None)
            else:
                cp["prefilter"] = False
            st.collision_part = cp or None
            on_change()
        pf.toggled.connect(pick_pf)
        self.form.addRow("Collision check", pf)
        if st.turntable:
            self.form.addRow("Turntable diameter (m)", spin(st.turntable.get("diameter", 0.8), 0.05, 5, 3,
                                                            lambda v: st.turntable.__setitem__("diameter", v)))
            self._table_fields(st, on_change, spin)
        # cell I/O: how the controller switches the spindle, water, wire motor and tool change
        io = QComboBox()
        io.addItem("None (posted as comments, with a warning)", "")
        io.addItem("Cell default (cells/<robot>_io.json, placeholders)", "default")
        if getattr(st, "cell_io", "") not in ("", "default"):
            io.addItem(Path(st.cell_io).name, st.cell_io)
        io.addItem("Choose a file ...", "?")
        io.setCurrentIndex(max(0, io.findData(getattr(st, "cell_io", ""))))

        def io_flag():
            from . import cable_ui as _cu
            _cu.mark_unfilled(io, io.currentData() in ("", "default"))
            io.setToolTip("Spindle, water, wire motor and tool change outputs of your cell (docs/CELL_IO.md)" + (
                "\nnot entered: the outputs are placeholders or posted as comments" if io.property("notFilled") else ""))

        def pick_io(_):
            v = io.currentData()
            if v == "?":
                fn, _f = QFileDialog.getOpenFileName(self, "Cell I/O definition", "", "JSON (*.json)")
                if not fn:
                    io.setCurrentIndex(0)
                    return
                v = fn
            st.cell_io = v
            io_flag()
            on_change()
        io.currentIndexChanged.connect(pick_io)
        io_flag()
        io.setToolTip("Spindle, water, wire motor and tool change outputs of your cell (docs/CELL_IO.md)")
        self.form.addRow("Cell I/O", io)
        if app is not None:
            gm = QComboBox()
            gm.addItem("Generic 3-axis (placeholder)", "")
            mdir = _examples_dir().parent / "gcode_machines"
            for f in sorted(mdir.glob("*.json")):
                gm.addItem(f.stem.replace("_", " "), str(f))
            gm.addItem("Choose a file ...", "?")
            gm.setCurrentIndex(max(0, gm.findData(app.gcode_machine)))

            def pick_gm(_):
                v = gm.currentData()
                if v == "?":
                    fn, _f = QFileDialog.getOpenFileName(self, "Milling machine definition", "", "JSON (*.json)")
                    v = fn or ""
                app.gcode_machine = v
                on_change()
            gm.currentIndexChanged.connect(pick_gm)
            gm.setToolTip("Machine definition used when posting ISO G-code (docs/POSTPROCESSORS.md)")
            self.form.addRow("G-code machine", gm)
            self._controller_group(st, on_change, app)

    def _controller_group(self, st, on_change, app):
        """Advanced: the controller profile (lithocam.controller): the program size limits of the robot's controller.
        The state shows as a badge; the fields are locked until Edit controller limits is confirmed. One group on the
        Station page, no program step."""
        native = controller.native_dialect(st.robot)
        box = QGroupBox("Advanced: controller limits")
        box.setObjectName("controller_group")
        v = QVBoxLayout(box)
        head = QHBoxLayout()
        badge = QLabel()
        badge.setObjectName("controller_badge")
        head.addWidget(badge)
        head.addStretch(1)
        v.addLayout(head)
        banner = QLabel("Run a dry run before production.")
        banner.setObjectName("controller_banner")
        theme.css(banner, "background:{banner_bg};color:{banner_text};padding:3px")
        banner.setWordWrap(True)
        v.addWidget(banner)
        why = QLabel()
        why.setObjectName("ctl_why")
        why.setWordWrap(True)
        v.addWidget(why)
        # KUKA controller generation (KR C2, KR C4, ...): a KRL post needs one, no silent assumption
        gens = controller.generations(st.robot, native)
        gen_box = QComboBox()
        gen_box.setObjectName("ctl_generation")
        gen_why = QLabel()
        gen_why.setObjectName("ctl_gen_why")
        gen_why.setWordWrap(True)
        if gens:
            gen_box.addItem("Not chosen", None)
            for g in gens:
                gen_box.addItem(g, g)
            gen_box.setToolTip("KR C2 and KR C4 take different KRL and have different program size limits. Choosing "
                               "one loads its suggested limits. A switch is recorded in the history; a dry run "
                               "passed for the other generation no longer counts.")
            gl = QFormLayout()
            gl.addRow("Controller generation", gen_box)
            v.addLayout(gl)
            v.addWidget(gen_why)
        fl = QFormLayout()
        ml, mb, nm, note, src = QSpinBox(), QSpinBox(), QLineEdit(), QLineEdit(), QLineEdit()
        for w, name in ((ml, "ctl_max_lines"), (mb, "ctl_max_bytes"), (nm, "ctl_naming"), (note, "ctl_note"),
                        (src, "ctl_source")):
            w.setObjectName(name)
        ml.setRange(0, 10_000_000)
        mb.setRange(0, 2_000_000_000)
        ml.setSpecialValueText("not set")
        mb.setSpecialValueText("no limit")
        ml.setToolTip("Lines per module. 0 or 'not set': no suggestion, programs post as one file (asks when long).")
        fl.addRow("Max lines per module", ml)
        fl.addRow("Max bytes per module (optional)", mb)
        fl.addRow("Module naming ({name}, {k})", nm)
        fl.addRow("Note", note)
        fl.addRow("Source of the numbers", src)
        v.addLayout(fl)
        row1, row2 = QHBoxLayout(), QHBoxLayout()
        btn = {}
        for key, label, r in (("edit", "Edit controller limits", row1), ("restore", "Restore suggested", row1),
                              ("dry", "Dry run", row1), ("record", "Record outcome ...", row2),
                              ("export", "Export ...", row2), ("import", "Import ...", row2)):
            b = QPushButton(label)
            b.setObjectName("ctl_btn_" + key)
            btn[key] = b
            r.addWidget(b)
        v.addLayout(row1)
        v.addLayout(row2)
        hist = QLabel()
        hist.setWordWrap(True)
        hist.setObjectName("ctl_history")
        v.addWidget(hist)
        self.form.addRow(box)
        fields = {"max_lines": ml, "max_bytes": mb, "module_naming": nm, "note": note, "source": src}
        used = controller.uses_limits(native)

        def refresh():
            p = controller.of_station(st)
            if gens:
                gen_box.blockSignals(True)
                gen_box.setCurrentIndex(max(0, gen_box.findData(p.get("generation"))))
                gen_box.blockSignals(False)
                missing = controller.generation_missing(p)
                from .cable_ui import mark_unfilled
                mark_unfilled(gen_box, missing)        # red until chosen: where a KRL post needs it (journeys D4)
                gen_box.setAccessibleDescription("Not chosen: a KRL post is refused until it is chosen" if missing
                                                 else "")
                gen_why.setText("<span style='color:{}'>{}</span>".format(theme.c("note_error"),
                                                                           controller.generation_message(p))
                                if missing else (str(p.get("generation_source") or "")))
            colour = theme.c({"suggested": "note_muted", "edited": "note_warn", "dry-run passed": "state_ready"}[p["state"]])
            badge.setText("<b style='color:{}'>{}</b> &nbsp; {}".format(colour, p["state"], controller.confidence(p)))
            banner.setVisible(p["state"] == "edited")
            ml.blockSignals(True)
            mb.blockSignals(True)
            ml.setValue(int(p["max_lines"] or 0))
            mb.setValue(int(p["max_bytes"] or 0))
            ml.blockSignals(False)
            mb.blockSignals(False)
            nm.setText(str(p["module_naming"]))
            note.setText(str(p["note"]))
            src.setText(str(p["source"] or p.get("suggestion_source", "")))
            unlocked = bool(getattr(app, "_ctl_unlocked", False)) and used
            for w in fields.values():
                w.setEnabled(unlocked)
            btn["edit"].setEnabled(used and not unlocked)
            for k in ("restore", "dry", "export", "import"):
                btn[k].setEnabled(used)
            gen_box.setEnabled(used)
            btn["record"].setEnabled(used and bool(p.get("package")))
            why.setText("" if used else "lithocam posts {} programs as one file; the controller limits are not "
                                        "used for this robot.".format(native))
            last = [h for h in p.get("history", [])][-3:]
            hist.setText("" if not last else "History: " + "; ".join(
                "{} {} {}".format(h["date"], h["kind"], ("{} {} -> {}".format(h["field"], h["old"], h["new"])
                                                         if h.get("field") else str(h.get("new") or ""))) for h in last))
        self._controller_refresh = refresh

        def apply(field, widget):
            val = widget.value() if isinstance(widget, QSpinBox) else widget.text()
            if field in ("max_lines", "max_bytes") and val == 0:
                val = None                      # "not set" / "no limit"
            app._controller_apply(field, val)
            refresh()
            on_change()
        for f, w in fields.items():
            w.editingFinished.connect(lambda f=f, w=w: apply(f, w))

        def pick_generation(_):
            g = gen_box.currentData()
            if g is not None:
                app._controller_generation(g)
            refresh()
            on_change()
        gen_box.currentIndexChanged.connect(pick_generation)
        btn["edit"].clicked.connect(lambda *_: (app._controller_unlock(), refresh()))
        btn["restore"].clicked.connect(lambda *_: (app._controller_restore(), refresh(), on_change()))
        btn["dry"].clicked.connect(lambda *_: (app._controller_dry_run(), refresh()))
        btn["record"].clicked.connect(lambda *_: (app._controller_record_dialog(), refresh()))
        btn["export"].clicked.connect(lambda *_: app._controller_export())
        btn["import"].clicked.connect(lambda *_: (app._controller_import(), refresh(), on_change()))
        refresh()

    def _table_fields(self, st, on_change, spin):
        """Who turns the table (operator, E1 or PLC I/O) and the E1 axis values. E1 is a coordinated external axis of
        a KUKA or ABB controller: it is disabled for a cell that cannot post it, with the reason."""
        ts = program.table_settings(st.turntable)
        dc = QComboBox()
        for key, label in (("operator", "Operator (the program stops)"), ("e1", "E1 (coordinated external axis)"),
                           ("io", "PLC through I/O (cell I/O request and done)")):
            dc.addItem(label, key)
        probe = program.Station(robot=st.robot, turntable={"driven": "e1"})
        why = program.check_table(probe)[1]
        e1_ok = not why
        it = dc.model().item(1)
        if not e1_ok:
            it.setEnabled(False)
            it.setToolTip(why[0])
        dc.setCurrentIndex(max(0, dc.findData(ts["driven"])))
        dc.setToolTip("Operator: the program stops while the operator turns the table.\n"
                      "E1: the table is an external axis of the controller, moved together with the arm.\n"
                      "PLC I/O: a request output and a done input of the cell I/O.\n"
                      + ("" if e1_ok else "E1 is not available here: " + why[0]))
        self.form.addRow("Table driven by", dc)
        status = QLabel()
        status.setWordWrap(True)
        e1_rows = []

        def show_status():
            mode, errs, warns = program.check_table(st)
            lines = ["<span style='color:{}'>{}</span>".format(theme.c("note_error"), e) for e in errs] + \
                    ["<span style='color:{}'>{}</span>".format(theme.c("note_warn"), w) for w in warns]
            status.setText("<br>".join(lines))
            for w in e1_rows:
                w.setEnabled(ts_mode() == "e1")

        def ts_mode():
            return str(st.turntable.get("driven", "operator") or "operator")

        def pick(_):
            st.turntable["driven"] = dc.currentData()
            show_status()
            on_change()
            self.table_mode_changed.emit(dc.currentData())
        dc.currentIndexChanged.connect(pick)
        ph = set(ts["placeholders"])

        def field(label, key, val, lo, hi, dec, to_store):
            mark = "  [placeholder]" if key in ph else ""
            w = spin(val, lo, hi, dec, to_store)
            w.setToolTip("PLACEHOLDER: no value comes from a real table; set it for your cell." if key in ph else
                         "Set for your cell")
            self.form.addRow(label + mark, w)
            e1_rows.append(w)
        lo_, hi_ = ts["e1_limits_deg"]

        def set_limit(k, v):
            cur = list(program.table_settings(st.turntable)["e1_limits_deg"])
            cur[k] = v
            st.turntable["e1_limits_deg"] = cur
        field("E1 travel, low (deg)", "e1_limits_deg", lo_, -3600, 3600, 1, lambda v: set_limit(0, v))
        field("E1 travel, high (deg)", "e1_limits_deg", hi_, -3600, 3600, 1, lambda v: set_limit(1, v))
        field("E1 speed (deg/s)", "e1_speed_deg_s", ts["e1_speed_deg_s"], 0.1, 3600, 1,
              lambda v: st.turntable.__setitem__("e1_speed_deg_s", v))
        field("E1 largest step per ruling (deg)", "e1_max_step_deg", ts["e1_max_step_deg"], 0.1, 360, 1,
              lambda v: st.turntable.__setitem__("e1_max_step_deg", v))
        self.form.addRow(status)
        show_status()

    def _tool_row(self, spec, key, label):
        w = QComboBox()
        w.addItem("(keep current)", "")
        fam = spec.tool_family
        for t in self.tools:
            if fam in ("", "any") or fam in lc.tool_operations(t.kind):
                w.addItem("{}  {}".format(t.id, t.name), t.id)
        cur = self.step.params.get(key, "")
        i = w.findData(cur)
        w.setCurrentIndex(max(i, 0))
        w.currentIndexChanged.connect(lambda *_: self._set(key, w.currentData()))
        self.form.addRow(label, w)

    def _set(self, k, v):
        if self.step is not None:
            self.step.params[k] = v
            self.edited.emit()

    def _set_label(self, t):
        if self.step is not None:
            self.step.label = t
            self.edited.emit()

    def _set_selection(self, k, name):
        if self.step is None:
            return
        if name:
            self.step.params[k] = name
        else:
            self.step.params.pop(k, None)
        self.edited.emit()

    def _set_model(self, k, w):
        """A second body typed as JSON: stored when it is a valid model, else the field turns red and nothing
        changes."""
        from .. import modelstack
        if self.step is None:
            return
        try:
            v = modelstack.check_params(self.step.spec.id, "modifier", {k: w.text()}, partial=True)[k]
        except modelstack.ModelError as e:
            theme.css(w, "border: 1px solid {error_border}")
            w.setToolTip(str(e))
            return
        theme.css(w, "")
        w.setToolTip("")
        if self.step.params.get(k) != v:
            self.step.params[k] = v
            self.edited.emit()


# ---------------------------------------------------------------- background expansion
class Expander(QObject):
    done = Signal(int, object, object)   # generation, expansion, error text
    progress = Signal(str)
    event = Signal(object)               # progress_events.ProgressEvent, for the progress panel (token: its operation)

    CANCELLED = "cancelled"         # the error text of a cancelled Generate (done signal)

    def __init__(self, station, robot, prog, tools, part, q0, collisions=False, leftover=None, gen=0, token=""):
        super().__init__()
        import threading
        self.token = token
        self.args = (station, robot, prog, tools, part, q0)
        self.collisions = collisions
        self.leftover = leftover      # livestock.LiveStock of the last stock run: the stock before each rest step
        self.gen = gen                # the studio's Generate counter: a result of an older Generate is dropped
        self.cancel = threading.Event()   # Cancel (studio): checked at every step and while waiting on workers

    def run(self):
        try:
            st, robot, prog, tools, part, q0 = self.args
            backend = None
            # the old text for the status bar, and structured events (steps, stages, counts) for the panel
            rep = PE.Reporter(self.event.emit, self.token,
                              legacy=lambda i, n, t: self.progress.emit("{}/{} {}".format(i + 1, n, t)))
            if self.collisions:   # Tesseract objects are created and used in this worker thread only
                from .planner import deferred_backend
                # built inside expand (this thread), after the CAM jobs went to the workers (SP3c)
                self.progress.emit("Loading the Tesseract cell (collision meshes) ...")
                rep.stage("cell")
                backend = deferred_backend(st, program.CELLS)
            program._check_cancel(self.cancel)
            ex = program.expand(st, robot, prog, tools, part, q0, backend=backend, leftover=self.leftover,
                                progress=rep, cancel=self.cancel)
            self.done.emit(self.gen, ex, None)
        except program.Cancelled:
            self.done.emit(self.gen, None, self.CANCELLED)
        except Exception:   # noqa: BLE001
            self.done.emit(self.gen, None, traceback.format_exc())


class JogChecker(QObject):
    """Collision check of the jogged robot pose, in its own worker thread (ACTION_PLAN N1). The Tesseract cell is
    built in this thread on the first request and rebuilt when the station changes (key). One discrete check per
    request: the arm at its joints, the turntable at its angle (a joint of the cell when the table is driven as E1,
    else the part placed at that angle), the bow saw in place of the spindle for a wire tool."""
    result = Signal(int, object, str)      # sequence number, contact (True / False, None = no check), text
    cell = Signal(str)                     # "start" when the cell of a new station is being built, "done" after it

    def __init__(self):
        super().__init__()
        import threading
        self._key = None
        self._be = None
        self.cancel = threading.Event()    # set when the window closes: the check stops at its next stage, no answer

    def check(self, req):
        seq, key, station, q, yaw, wire = req      # station: a copy when the key changed, else None
        if self.cancel.is_set():
            return
        try:
            if key != self._key:
                if station is None:
                    raise ValueError("station copy missing for a new key")
                from .planner import make_backend
                self.cell.emit("start")
                try:
                    self._be, self._key, self._station = make_backend(station, program.CELLS), key, station
                    self._serr = []
                    if self._be is not None and not self.cancel.is_set():
                        from .. import cellscene
                        self._serr, _ = cellscene.prepare(self._be, station)     # table, floor, fixtures
                finally:
                    self.cell.emit("done")
                if self.cancel.is_set():           # a cell cut short is not kept
                    self._key = None
                    return
            be, station = self._be, self._station
            if be is None:
                self.result.emit(seq, None, "jog collision check off: tesseract-robotics is not installed")
                return
            if getattr(self, "_serr", None):
                # fail closed (2026-12-06): a cell with set-up errors gives no verdict, never a clear one
                self.result.emit(seq, None, "jog collision check refused: the cell set-up has errors: {}".format(
                    "; ".join(self._serr)))
                return
            if hasattr(be, "set_tool_mode"):
                be.set_tool_mode("wire" if wire else "spindle")
            if hasattr(be, "place_part"):
                be.place_part(station.work_frame(), float(yaw))
            if self.cancel.is_set():
                return
            from .planner import collides
            hit = collides(be, np.asarray(q, dtype=float), float(yaw))
            self.result.emit(seq, bool(hit), "contact: the robot touches the cell or the part" if hit else "")
        except Exception as e:   # noqa: BLE001 - a failed check is reported, the jog goes on
            self._key = None
            self.result.emit(seq, None, "jog collision check failed: {}".format(e))


class StockWorker(QObject):
    """studio.process.simulate_stock in a worker thread. `gen` tells a stale run from the current one."""
    done = Signal(int, object, object)   # generation, StockRun, error text
    progress = Signal(str)
    event = Signal(object)               # progress_events.ProgressEvent (the cuts done of the cuts in all)

    CANCELLED = "cancelled"         # the error text of a cancelled run (done signal)

    def __init__(self, gen, station, robot, expansion, tools, token=""):
        super().__init__()
        import threading
        self.gen = gen
        self.token = token
        self.args = (station, robot, expansion, tools)
        self.cancel = threading.Event()   # Cancel: checked before every cut (studio.process.simulate_stock)

    def run(self):
        try:
            from . import process
            st, robot, ex, tools = self.args
            rep = PE.Reporter(self.event.emit, self.token)
            rep.stage("stock")
            run = process.simulate_stock(st, robot, ex, tools,
                                         progress=lambda i, n, t: (self.progress.emit(t), rep.stage("stock", i, n)),
                                         cancel=self.cancel)
            self.done.emit(self.gen, run, None)
        except program.Cancelled:
            self.done.emit(self.gen, None, self.CANCELLED)
        except Exception:   # noqa: BLE001
            self.done.emit(self.gen, None, traceback.format_exc())


class ProcessWorker(QObject):
    """studio.process.process_check in a worker thread."""
    done = Signal(int, object, object)   # generation, ProcessReport, error text
    progress = Signal(str)
    event = Signal(object)               # progress_events.ProgressEvent (the stage of the check)

    CANCELLED = "cancelled"

    def __init__(self, gen, station, robot, run, expansion, tools, constants, prog=None, token=""):
        super().__init__()
        import threading
        self.gen = gen
        self.token = token
        self.args = (station, run, expansion, robot, tools, constants, prog)
        self.cancel = threading.Event()   # Cancel: checked per cut step and per solver iteration of the part check

    def run(self):
        try:
            from . import process
            st, run, ex, robot, tools, c, prog = self.args
            stages = PE.Reporter(self.event.emit, self.token)
            stages.stage("forces")

            def told(text):                    # process_check reports once, before the part check
                self.progress.emit(text)
                stages.stage("partcheck")
            rep = process.process_check(st, run, ex, robot, tools, c, progress=told, prog=prog, cancel=self.cancel)
            self.done.emit(self.gen, rep, None)
        except program.Cancelled:
            self.done.emit(self.gen, None, self.CANCELLED)
        except Exception:   # noqa: BLE001
            self.done.emit(self.gen, None, traceback.format_exc())


class ConstantsDialog(QDialog):
    """Process-check constants: one field per constant, prefilled from the sourced rows (each labelled with its
    source). A blank field skips the checks that need it."""

    def __init__(self, parent, material, robot, previous=None):
        super().__init__(parent)
        from . import process
        self.setWindowTitle("Process check constants")
        self.setMinimumWidth(720)
        v = QVBoxLayout(self)
        head = QLabel("Material <b>{}</b>, robot <b>{}</b>. Values from lithocam.materials_mechanics are prefilled "
                      "with their source; edit or clear any field. A blank field skips the check that needs it."
                      .format(material, robot))
        head.setWordWrap(True)
        v.addWidget(head)
        form = QFormLayout()
        self.sourced = process.sourced_constants(material, robot)
        self.fields = {}
        previous = previous or {}
        for c in process.CONSTANTS + process.OPTIONAL:
            box = QWidget()
            bl = QVBoxLayout(box)
            bl.setContentsMargins(0, 0, 0, 4)
            ed = QLineEdit()
            s = self.sourced.get(c.key)
            if c.key in previous:
                ed.setText("" if previous[c.key] is None else "{:g}".format(previous[c.key]))
            elif s is not None:
                ed.setText("{:g}".format(s.value))
            src = QLabel(("source: " + s.text) if s is not None else
                         "no sourced row: enter a value, or leave blank to skip the {}".format(c.used_for))
            src.setWordWrap(True)
            src.setTextInteractionFlags(Qt.TextSelectableByMouse)
            theme.css(src, "color: {quiet}; font-size: 8pt")
            bl.addWidget(ed)
            bl.addWidget(src)
            form.addRow("{} ({})\n{}".format(c.key, c.unit, c.used_for), box)
            self.fields[c.key] = ed
        w = QWidget()
        w.setLayout(form)
        sa = QScrollArea()
        sa.setWidget(w)
        sa.setWidgetResizable(True)
        sa.setMinimumHeight(420)
        v.addWidget(sa, 1)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        v.addWidget(bb)

    def values(self):
        """{key: value} for fields the user set or changed, {key: None} for cleared sourced fields; unchanged
        sourced fields are left out, so the report names their row."""
        out = {}
        for k, ed in self.fields.items():
            t = ed.text().strip()
            s = self.sourced.get(k)
            if not t:
                if s is not None:
                    out[k] = None
                continue
            try:
                val = float(t)
            except ValueError:
                raise ValueError("{}: '{}' is not a number".format(k, t))
            if s is None or abs(val - s.value) > 1e-12 * max(abs(s.value), 1.0):
                out[k] = val
        return out


class ElidingStatusBar(QStatusBar):
    """The status bar of the studio. A message longer than the room left of the permanent texts ("Result of ...")
    is cut with "..." on one line; the whole message is the tooltip. It is never cut inside its first clause (the
    words up to the first ":", "." or ";"): when that clause does not fit beside the permanent texts, they step
    aside while the message shows ("Not poste..." said nothing). The time a message stays is kept."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.full_message = ""
        self._until = None                      # time.monotonic() at which the message goes; None: it stays
        self._permanent: List[QWidget] = []
        self._stepped_aside: List[QWidget] = []  # permanent texts hidden for a message's first clause
        self.messageChanged.connect(lambda m: None if m else self._cleared())

    def _cleared(self):
        self.full_message, self._until = "", None
        self.setToolTip("")
        self._step_back()

    def _step_back(self):
        for w in self._stepped_aside:
            try:
                w.show()
            except RuntimeError:
                pass
        self._stepped_aside = []

    @staticmethod
    def first_clause(line: str) -> str:
        """The words of a message up to and including its first ":", "." or ";" (followed by a space or the end),
        or the whole message."""
        import re as _re
        m = _re.search(r"[:.;](\s|$)", line)
        return line[:m.start() + 1] if m else line

    def addPermanentWidget(self, widget, stretch: int = 0):
        self._permanent.append(widget)
        super().addPermanentWidget(widget, stretch)

    def room(self) -> int:
        used = sum(w.sizeHint().width() + 12 for w in self._permanent if w.isVisible())
        return max(self.width() - used - 24, 60)

    def _elided(self, text: str) -> str:
        line = " ".join(str(text).split())
        fm = self.fontMetrics()
        clause = self.first_clause(line)
        if clause != line and fm.horizontalAdvance(clause + " \u2026") > self.room():
            for w in self._permanent:            # the first clause first: the permanent texts step aside
                if w.isVisible() and w.property("steps_aside"):
                    w.hide()
                    self._stepped_aside.append(w)
        shown = fm.elidedText(line, Qt.ElideRight, self.room())
        if len(shown.rstrip("\u2026")) < len(clause):
            shown = clause + ("" if clause == line else " \u2026")
        return shown

    def showMessage(self, text: str, timeout: int = 0):
        import time as _time
        self._step_back()                       # a new message: the permanent texts come back unless it needs them
        self.full_message = text or ""
        self._until = (_time.monotonic() + timeout / 1000.0) if timeout else None
        shown = self._elided(self.full_message) if self.full_message else ""
        self.setToolTip(self.full_message if shown != self.full_message else "")
        super().showMessage(shown, timeout)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        if self.full_message and self.currentMessage():
            import time as _time
            left = 0 if self._until is None else max(int((self._until - _time.monotonic()) * 1000), 1)
            QStatusBar.showMessage(self, self._elided(self.full_message), left)


# ---------------------------------------------------------------- main window
class _GpuProbe(QObject):
    """Asks lithocam.gpu.devices.probe in a daemon thread (the probe runs a child process) and emits `done` with its
    answer in the GUI thread. Never raises into the studio."""
    done = Signal(object)

    def start(self) -> None:
        import threading

        def run():
            try:
                from ..gpu import devices as GD
                p = GD.probe(timeout=120.0)
            except Exception as e:  # noqa: BLE001
                p = {"status": "GPU: none (CPU path: {})".format(e), "report": "GPU\n  probe failed: {}".format(e)}
            try:
                self.done.emit(p)
            except RuntimeError:     # the window closed first
                pass
        threading.Thread(target=run, name="gpu-probe", daemon=True).start()


# the studio message of the built-in dome example (Studio._demo): its feeds and link data are EXAMPLE values
DEMO_EXAMPLE_NOTE = ("Demo values are EXAMPLE values (feeds, link speed and travel, unwind pose, spindle run-down, "
                     "safe height, approach, home), not those of any cell: set your cell's before posting.")
DEMO_HOME_CODE = 0      # the closed-form arm configuration the dome example is cut in (its EXAMPLE home is in it)


class Studio(QMainWindow):
    jog_request = Signal(object)         # to the JogChecker worker: (seq, key, station copy or None, q, yaw, wire)
    # the panel contract (studio.panels): what a panel module may connect to
    generated = Signal(object)            # after a Generate (or a loaded result) is on screen: the program.Expansion
    selection_changed = Signal()          # after the work tree's current item changed (station, program or step)
    station_changed = Signal()            # after a station was opened or made new, or its settings were edited
    states_changed = Signal()             # after the operation states changed (window.machine, window.allowed)
    issues_changed = Signal()             # after the Issues rows changed (window.issues_rows())
    checklist_changed = Signal()          # after the "Part to program" rows changed (window.checklist_rows())
    JOG_THROTTLE_MS = 80                  # at most one jog collision check per this interval; the latest pose wins
    CLOSE_WAIT_S = 20.0                   # closing waits this long for the workers to stop at their next check
    JOG_CLOSE_WAIT_S = 10.0               # and this long for a collision cell that is being loaded
    PROCESS_HINT = "Process check: Generate program (F5), then press Process check on the Machining toolbar."
    # the one next action before a result, in the same words in the step list, the strip's button and the status
    # bar (owner's UI review, task 100); left_ui.NEXT_ACTION and states.WORDS say the same
    NEXT_GENERATE = "Generate program (F5)"
    # Cancel asks first once the job has run this long (seconds; LITHOCAM_CANCEL_CONFIRM_S, 0 = never ask). One
    # minute: below it, running the job again costs less than answering a question every time; above it an Esc
    # pressed by accident throws away real work.
    CANCEL_CONFIRM_S = 60.0
    ask_before_discard = False            # interactive runs (main() sets it): ask before unsaved changes are lost
    SMALL_HEIGHT = 860                    # below this window height the right docks share one place (tabs)
    OBJECTS_MIN_HEIGHT = 140              # the Objects dock's content may shrink to this (it scrolls below)
    OBJECTS_MAX_MIN_WIDTH = 420           # the Objects dock is never held wider than this by its tabs
    TREE_MIN_ROWS = 5                     # the work tree never shrinks below this many rows

    def __init__(self, status=None):
        """`status`: a callable(text) told what start-up is doing (the splash's status line), or None."""
        super().__init__()
        self._status = ElidingStatusBar(self)         # a long message never runs into the permanent texts
        self.setStatusBar(self._status)               # (kept: its Python side holds the override)
        status = status or (lambda _t: None)
        status("Building the window ...")
        self.setWindowTitle("lithocam studio")
        self.resize(1600, 960)
        import time
        self._t_start = time.monotonic()
        # the operation states (studio.states): which result counts, what runs, what the user may do. The data
        # (the plan, the stock run, the worker handles) stays in the attributes below; the machine decides.
        self.machine = SM.Machine()
        self._payload = None             # what the machine action in work installs (a plan, a stock run, a report)
        self.station = program.Station()
        self.part = None                 # (tris mm, TriMesh)
        self.part_tris = None
        self.tool_lib: List = []
        self._expansion: Optional[program.Expansion] = None     # read it as window.expansion
        self._expanded_prog = None       # the program (of the station) the plan on screen was made from
        self.sim_q: np.ndarray = np.zeros((0, 6))
        self.view = CellView()
        self._threads = []               # (thread, worker) still running; finished ones are dropped
        self._stock_run = None           # studio.process.StockRun of the plan on screen (window.stock_run)
        self.process_report = None       # studio.process.ProcessReport of stock_run
        self._stock_gen = 0              # identity of the newest stock run: a reply of an abandoned run is dropped
        self._process_run = 0            # the same for the process check
        self._expander = self._stock_worker = self._process_worker = None    # the workers in flight
        self._gen_flight = None          # the Generate in flight: its number, program, start time and signature
        self._gen_wait = None            # the token of a Generate that waits for a detection
        self._ready_said = False
        self._saved_json = None          # the station as last opened, made new or saved (None while starting)
        self._post_refusal = ""          # why the last Post was refused; shown beside the button
        self._gate_cache = None
        self._stock_shown = None         # frame position shown
        self._after_stock = None         # callable run once the stock run is in (batch modes, process check)
        self._after_process = None
        self._constants_given = {}       # the dialog's last entries
        self.step_feeds = {}             # id(Step) -> process.StepFeed of the current stock run
        self._yaw = 0.0                  # table angle the 3D view shows (radians)
        self.gcode_machine = ""          # milling machine definition for the G-code post ("" = generic 3-axis)
        from .undo import UndoStack
        self._undo = UndoStack()         # undo and redo of the program edits (studio.undo; Edit menu)
        self._undo_station = None        # the station the stack belongs to: another one starts it again
        self._undo_reset_due = True      # a part or a tool library was replaced: the stack starts again

        # centre: view + simulation bar
        centre = QWidget()
        cv = QVBoxLayout(centre)
        cv.setContentsMargins(0, 0, 0, 0)
        self.view_container = QWidget.createWindowContainer(self.view.win)
        self.view_container.setMinimumSize(480, 420)
        cv.addWidget(self.view_container, 1)
        # UR's required copyright line (terms 1.4.3): shown while fetched UR meshes are drawn, hidden otherwise; no colour of
        # its own, so it follows the light or dark palette
        self.ur_credit = QLabel(ur_meshes.COPYRIGHT_LINE)
        self.ur_credit.setObjectName("ur_credit")
        self.ur_credit.setWordWrap(True)
        self.ur_credit.setVisible(False)
        cv.addWidget(self.ur_credit)
        # the progress panel (studio.progress_ui.attach, through studio.panels at the end of this method) goes
        # under the 3D view; until it is attached, and if it cannot be, a stand-in that shows nothing
        self.centre_layout = cv
        self.progress_panel = PE.NullPanel()
        self._gen_progress = self._stock_progress = self._process_progress = self._cell_progress = None
        self._open_progress = None
        bar = QHBoxLayout()
        st = self.style()
        self.btn_play = QToolButton()
        self.btn_play.setIcon(st.standardIcon(QStyle.SP_MediaPlay))
        self.btn_play.setCheckable(True)
        self.btn_play.toggled.connect(self._play)
        self.sim = QSlider(Qt.Horizontal)
        self.sim.valueChanged.connect(self._scrub)
        self.sim_speed = QComboBox()
        for s in (1, 2, 5, 10, 25, 100):
            self.sim_speed.addItem("x{}".format(s), s)
        self.sim_speed.setCurrentIndex(2)
        self.sim_label = QLabel("no simulation")
        bar.addWidget(self.btn_play)
        bar.addWidget(self.sim, 1)
        bar.addWidget(self.sim_speed)
        bar.addWidget(self.sim_label)
        # one click frames the 3D view (owner's UI review, task 100): the stone and the tool tip, or the whole cell
        self.btn_fit_part = QToolButton()
        self.btn_fit_part.setObjectName("fit_part")
        self.btn_fit_part.setText("Fit part")
        self.btn_fit_part.setToolTip("Frame the stone and the tool tip in the 3D view")
        self.btn_fit_part.clicked.connect(lambda *_: self.frame_part())
        self.btn_fit_cell = QToolButton()
        self.btn_fit_cell.setObjectName("fit_cell")
        self.btn_fit_cell.setText("Fit cell")
        self.btn_fit_cell.setToolTip("Frame the whole robot, its spindle and the part in the 3D view")
        self.btn_fit_cell.clicked.connect(lambda *_: self.frame_cut())
        bar.addWidget(self.btn_fit_part)
        bar.addWidget(self.btn_fit_cell)
        cv.addLayout(bar)
        self.setCentralWidget(centre)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)

        # docks
        self.tree = WorkTree()
        self.tree.itemSelectionChanged.connect(self._selected)
        self.tree.changed.connect(self._sync_programs)
        self.tree.request_add.connect(self._add_step_at)
        self.tree.setContextMenuPolicy(Qt.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self._tree_menu)
        self.tree.itemDoubleClicked.connect(
            lambda it, _c: self._goto_target(it.data(0, ROLE + 2)) if it.data(0, ROLE + 1) == "target" else None)
        self.palette = QToolBox()          # filled by _fill_operations
        self.tools_panel = ToolPanel()
        self.tools_panel.assign.connect(self._assign_tool)
        self.tools_panel.btn_load.clicked.connect(self._load_tools)
        self.tools_panel.btn_save.clicked.connect(self._save_tools)
        objects = QTabWidget()
        objects.addTab(self.palette, "Operations")
        objects.addTab(self.tools_panel, "Tools")
        self.objects_tabs = objects
        self.robot_panel = RobotPanel()
        self._pose_origin = "startup pose"     # where the pose shown comes from (_cell_teach_source)
        self.robot_panel.moved.connect(lambda *_: setattr(self, "_pose_origin", "jogged"))
        self.robot_panel.moved.connect(self._robot_moved)
        self.robot_panel.teach.connect(self._teach)
        self.robot_panel.robot_changed.connect(self._set_robot)
        self.robot_panel.spindle_changed.connect(self._set_spindle)
        self.robot_panel.save_target.connect(lambda: self._save_target())
        self.robot_panel.frame.currentIndexChanged.connect(lambda *_: self._robot_moved(self.robot_panel.q))
        self.view.win.on_gizmo = self._gizmo_moved
        self.props = Properties()
        self.props.edited.connect(self._step_edited)
        self.props.teach_into.connect(self._teach_into)
        self.props.table_mode_changed.connect(self._table_mode_changed)
        # model stack and selection tool (studio.model_ui): two more tabs beside Operations and Tools
        from .model_ui import ModelController
        self.modeller = ModelController(self)
        objects.addTab(self.modeller.panel, "Model")
        objects.addTab(self.modeller.select, "Select")
        # the Cell setup page (studio.cell_setup_ui, owner plan 2026-12-05): the cell's readiness checklist and data
        from .cell_setup_ui import CellSetupPage, TITLE as _CELL_TITLE
        self.cell_page = CellSetupPage()
        self.cell_page.teach_source = self._cell_teach_source
        self.cell_page.changed.connect(self._cell_changed)
        objects.addTab(self.cell_page, _CELL_TITLE)
        objects.currentChanged.connect(self._objects_tab)
        self.props.pick_selection.connect(self.modeller.open_for_step)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.output = QPlainTextEdit()
        self.output.setReadOnly(True)
        self.output.setFont(QFont("Consolas", 9))
        from .trajplot import TrajectoryPlot
        self.traj = TrajectoryPlot()
        self.traj.seek.connect(lambda i: self.sim.setValue(i))
        bottom = OutputTabs()
        self.issues = QListWidget()
        self.issues.setToolTip("Errors block posting; warnings need a look. Generate refreshes the list.")
        bottom.addTab(self.issues, "Issues")
        self.leftover_legend = QLabel("No leftover map. Generate, tick Stock, then choose a stage in 'Leftover map'.")
        self.leftover_legend.setTextFormat(Qt.RichText)
        self.leftover_legend.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        self.leftover_legend.setWordWrap(True)
        self.leftover_legend.setMargin(6)
        bottom.addTab(self.traj, "Joint trajectory")
        bottom.addTab(self.log, "Log")
        bottom.addTab(self.output, "Posted program")
        self.process_text = QPlainTextEdit()
        self.process_text.setReadOnly(True)
        self.process_text.setFont(QFont("Consolas", 9))
        self.process_text.setPlainText(self.PROCESS_HINT)
        bottom.addTab(self.process_text, "Process")
        # the legend scrolls in its tab: a wrapped legend held the Output dock (and the window) 838 px high once a map
        # was shown (UI journeys D6, 2026-12-05); in a scroll area it keeps its whole height and the window its size
        legend_scroll = QScrollArea()
        legend_scroll.setObjectName("leftover_scroll")
        legend_scroll.setWidget(self.leftover_legend)
        legend_scroll.setWidgetResizable(True)
        legend_scroll.setFrameShape(QScrollArea.NoFrame)
        legend_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)   # it wraps: nothing is to the right
        bottom.addTab(legend_scroll, "Leftover")
        self.bottom_tabs = bottom
        self.replaced_tabs = {}          # old tab title -> the widget a panel replaced (window.replace_tab)
        self._tab_alias = {id(self.leftover_legend): legend_scroll}     # show_tab(leftover_legend) shows its tab
        self._checklist_hook = None
        self._checklist_rows = []
        self.checklist = QListWidget()
        self.checklist.setToolTip("Part to program, in order. Grey: to do; green: done; amber: needs a look.")
        self.checklist.itemDoubleClicked.connect(self._checklist_go)
        d_check = self._dock("Part to program", self.checklist, Qt.LeftDockWidgetArea)
        d_tree = self._dock("Work tree", self.tree, Qt.LeftDockWidgetArea)
        # the Objects tabs scroll inside their dock: the dock may be dragged smaller than the tallest tab (Select,
        # about 360 px), so the work tree above it can grow; the Objects dock is the one that gives way
        obj_scroll = ObjectsScroll()
        obj_scroll.setObjectName("objects_scroll")
        obj_scroll.setWidget(objects)
        obj_scroll.setWidgetResizable(True)
        obj_scroll.setFrameShape(QScrollArea.NoFrame)
        obj_scroll.setMinimumHeight(self.OBJECTS_MIN_HEIGHT)
        d_obj = self._dock("Objects", obj_scroll, Qt.LeftDockWidgetArea)
        d_rob = self._dock("Robot panel", self.robot_panel, Qt.RightDockWidgetArea, scroll=True)
        d_rob.widget().setMinimumHeight(380)
        d_props = self._dock("Properties", self.props, Qt.RightDockWidgetArea, scroll="fit")
        d_out = self._dock("Output", bottom, Qt.BottomDockWidgetArea)
        # the side columns run the full height; the output tabs sit only under the 3D view
        self.setCorner(Qt.BottomLeftCorner, Qt.LeftDockWidgetArea)
        self.setCorner(Qt.BottomRightCorner, Qt.RightDockWidgetArea)
        self._dock_sizes = ([d_check, d_tree, d_obj], [200, 380, 320], [d_rob, d_props], [430, 520], d_out)
        self._left_docks = [d_check, d_tree, d_obj]
        self._posted_key = None
        self._toolbars()
        self.statusBar().showMessage("Starting ...")
        # Generate runs in a worker thread; while it runs a second Generate (F5, the checklist) and Post are refused
        # (window.machine: region Generate). _gen_busy is a read-only view of that state.
        self._gen_count = 0              # bumps on every Generate; the number of the worker's reply
        # the state of the result in words, always on screen (a mark and a word, then the way forward)
        self.state_label = QLabel("")
        self.state_label.setObjectName("result_state")
        self.state_label.setAccessibleName("State of the result")
        self.state_label.setTextFormat(Qt.RichText)
        self.state_label.setProperty("steps_aside", True)   # a long message's first clause comes first
        self.statusBar().addPermanentWidget(self.state_label)
        # a chip while anything runs; a click brings the progress panel back (it stays docked under the 3D view)
        self.busy_label = QPushButton("")
        self.busy_label.setObjectName("busy_chip")
        self.busy_label.setFlat(True)
        self.busy_label.setAccessibleName("What is running; press to show the progress panel")
        self.busy_label.setToolTip("Show the progress panel")
        self.busy_label.clicked.connect(self._show_progress)
        self.busy_label.setVisible(False)
        self.statusBar().addPermanentWidget(self.busy_label)
        # the GPU line (lithocam.gpu.devices): asked once, in a child process, after the window is up, so the Warp
        # import never delays the start and a failure only changes the text; a click opens the About box
        self.gpu_label = QPushButton("GPU: checking ...")
        self.gpu_label.setObjectName("gpu_chip")
        self.gpu_label.setFlat(True)
        self.gpu_label.setAccessibleName("GPU in use; press for details")
        self.gpu_label.setToolTip("The GPU the planner uses, or why the CPU path runs. Press for details.")
        self.gpu_label.clicked.connect(self._about)
        self.statusBar().addPermanentWidget(self.gpu_label)
        # the alpha notice, always on screen (task 101 review): this build is a simulation and dry-run alpha
        from .. import __version__ as _lc_version
        self.alpha_badge = QLabel("ALPHA {}: simulation and dry-run only".format(_lc_version))
        self.alpha_badge.setObjectName("alpha_badge")
        self.alpha_badge.setAccessibleName("Alpha notice")
        self.alpha_badge.setToolTip("Every program is a simulation file until you check it in the robot maker's "
                                    "simulator and dry-run it with the spindle off. See KNOWN_GAPS.")
        f = self.alpha_badge.font()
        f.setBold(True)
        self.alpha_badge.setFont(f)
        self.statusBar().addPermanentWidget(self.alpha_badge)
        self._gpu_probe = _GpuProbe(self)
        self._gpu_probe.done.connect(self._gpu_known)
        self._gpu_info = None            # the probe's answer: {"status", "report", "info"}
        QTimer.singleShot(1500, self._gpu_probe.start)
        # collision-checked jogging (N1): requests are throttled here, checked in the JogChecker thread
        self._jog_seq = 0                # sequence of the latest jogged pose
        self._jog_inflight = False       # a check is running in the worker
        self._jog_key = None             # station key the worker's cell was built from
        self._wire_mounted = False
        self._jog_timer = QTimer(self)
        self._jog_timer.setSingleShot(True)
        self._jog_timer.setInterval(self.JOG_THROTTLE_MS)
        self._jog_timer.timeout.connect(self._jog_send)
        self._jog_thread = QThread(self)
        self._jog_worker = JogChecker()
        self._jog_worker.moveToThread(self._jog_thread)
        self.jog_request.connect(self._jog_worker.check)
        self._jog_worker.result.connect(self._jog_result)
        self._jog_worker.cell.connect(self._jog_cell)
        self._jog_thread.start()

        self._load_builtin_tools()
        status("Loading the robot ...")
        self._set_robot("ur10e", first=True)
        status("Loading the demo part ...")
        self._demo()
        self._view("iso")
        self.tree.setCurrentItem(self.tree.topLevelItem(0))     # Station settings in Properties at start
        from . import panels
        self.attached_panels = panels.attach_all(self)          # the panel modules of studio.panels.PANELS
        theme.on_change(self._restyle)                          # texts that carry a colour follow the look
        self._sync_colour_actions()
        self._saved_json = self.station.to_json()
        self._fit_small_screen()
        self._fit_left_column()
        self._fit_room()
        self._fire(SM.Event.STARTED)
        if not self.robot_panel.jog_check.isChecked():          # else the first jog check's answer says Ready
            QTimer.singleShot(0, self._say_ready)

    def _gpu_known(self, p) -> None:
        """The GPU probe answered (or failed): the status bar text and the tooltip."""
        self._gpu_info = p
        try:
            self.gpu_label.setText(str(p.get("status") or "GPU: unknown"))
            self.gpu_label.setToolTip(str(p.get("report") or ""))
        except RuntimeError:             # the window is gone
            pass

    def _about(self, *_) -> None:
        """About box: the version and the GPU block (devices, the chosen one and why, driver, toolkit)."""
        from .. import __version__
        p = self._gpu_info or {"report": "GPU\n  not asked yet (it is asked a moment after start)"}
        QMessageBox.about(self, "About lithocam", "lithocam {}\n\n{}".format(__version__, p.get("report") or ""))

    def showEvent(self, e):
        super().showEvent(e)
        self._fit_room()
        if getattr(self, "_dock_sizes", None):             # Qt applies dock sizes only once the window is shown
            left, lsz, right, rsz, out = self._dock_sizes
            self._dock_sizes = None
            def apply():
                if self._restore_layout():                      # the sizes the user left the docks at
                    return
                h = max(self.height(), 600)
                self.resizeDocks([out], [int(h * 0.2)], Qt.Vertical)        # the 3D view keeps most of the height
                self.reset_left_split()
                self.resizeDocks(right, [int(v * h / 1000) for v in rsz], Qt.Vertical)
                self.fit_view_width()
            QTimer.singleShot(400, apply)

    VIEW_MIN_SHARE = 0.5      # the default layout gives the 3D view at least this share of the window width

    def fit_view_width(self) -> None:
        """The default layout: the 3D view at least VIEW_MIN_SHARE of the window width (owner's UI review, task
        100). The left and right columns share the rest in the proportions they have while respecting each column's
        minimum width: if one column hits its minimum, the excess is trimmed from columns that still have slack. A
        layout the user left is not changed (showEvent restores it instead)."""
        cols, widths, mins = [], [], []
        for area in (Qt.LeftDockWidgetArea, Qt.RightDockWidgetArea):
            docks = [d for d in self.findChildren(QDockWidget) if d.isVisible() and not d.isFloating()
                     and self.dockWidgetArea(d) == area]
            if not docks:
                continue
            rep = max(docks, key=lambda d: d.width())
            if rep.width() > 0:
                cols.append(rep)
                widths.append(rep.width())
                mins.append(max(max(d.minimumWidth(), d.minimumSizeHint().width()) for d in docks))
        total = sum(widths)
        sep = self.style().pixelMetric(QStyle.PM_DockWidgetSeparatorExtent)
        room = int(self.width() * (1.0 - self.VIEW_MIN_SHARE)) - len(cols) * sep
        if not cols or total <= room:
            return
        targets = [max(m, int(w * room / float(total))) for w, m in zip(widths, mins)]
        while sum(targets) > room:
            excess = sum(targets) - room
            slack = [t - m for t, m in zip(targets, mins)]
            total_slack = sum(slack)
            if total_slack <= 0:
                break
            for i in range(len(targets)):
                if slack[i] > 0:
                    targets[i] -= min(slack[i], int(excess * slack[i] / float(total_slack)))
            rem = sum(targets) - room
            for i in range(len(targets)):
                if rem <= 0:
                    break
                cut = min(rem, targets[i] - mins[i])
                targets[i] -= cut
                rem -= cut
        self.resizeDocks(cols, [max(1, t) for t in targets], Qt.Horizontal)

    # ---- the left column: three docks one above the other; the separators between them are the drag handles
    def _fit_left_column(self) -> None:
        """Minimums so no dock of the left column collapses by a drag: the work tree keeps TREE_MIN_ROWS rows, the
        checklist strip its own height (its layout), the Objects tabs scroll below OBJECTS_MIN_HEIGHT."""
        rh = self.tree.sizeHintForRow(0) if self.tree.topLevelItemCount() else -1
        rh = max(rh, self.tree.fontMetrics().height() + 4)
        self.tree.setMinimumHeight(self.TREE_MIN_ROWS * rh + 2 * self.tree.frameWidth() + 2)
        # the Objects tabs keep their own minimum width: a dock dragged narrower cut their right edge off ("Fits
        # this par"). The widest tab (after the panels added theirs) sets it, with room for the vertical scroll bar
        obj = self.findChild(QScrollArea, "objects_scroll")
        if obj is not None:
            # the Operations tab always whole; the other tabs too while that stays within OBJECTS_MAX_MIN_WIDTH (in
            # the system font the Tools and Tool cards tabs want more: they scroll sideways, the window still fits
            # 1366 x 768)
            for i in range(self.objects_tabs.count()):        # every tab, the panels' own tabs too
                narrow_combos(self.objects_tabs.widget(i))
            sb = self.style().pixelMetric(QStyle.PM_ScrollBarExtent) + 2 * obj.frameWidth() + 2
            ops = getattr(self, "operations_panel", None) or self.palette
            want = max(ops.minimumSizeHint().width() + sb,
                       min(self.objects_tabs.minimumSizeHint().width() + sb, self.OBJECTS_MAX_MIN_WIDTH))
            if isinstance(obj, ObjectsScroll):          # the tab shown may want more later: the hint follows it
                obj.base, obj.cap = want, max(want, self.OBJECTS_MAX_MIN_WIDTH)
                obj.updateGeometry()
            else:
                obj.setMinimumWidth(want)

    def _left_column(self) -> list:
        return [d for d in getattr(self, "_left_docks", []) if d.isVisible() and not d.isFloating()
                and self.dockWidgetArea(d) == Qt.LeftDockWidgetArea]

    def reset_left_split(self) -> None:
        """The default split of the left column (also a double click on a separator between its docks): the
        checklist strip at its own height, the Objects tabs at their natural height when there is room (they give
        way first), the work tree the rest, in the proportions of window.left_dock_weights (a panel may set them)."""
        docks = self._left_column()
        if len(docks) != 3:
            return
        strip, tree, obj = docks
        total = sum(d.height() for d in docks)
        if total <= 0:
            return
        weights = list(getattr(self, "left_dock_weights", None) or (200, 380, 320))
        s = strip.minimumSizeHint().height()
        title = obj.height() - obj.widget().height() if obj.widget() is not None else 0
        natural = self.objects_tabs.minimumSizeHint().height() + max(title, 0) + 2
        o = int(weights[2] * total / float(sum(weights)))
        o = max(o, min(natural, total - s - tree.minimumSizeHint().height()))
        self.resizeDocks([strip, tree, obj], [s, max(total - s - o, 1), o], Qt.Vertical)

    def left_separator_at(self, pos) -> int:
        """The index (0: above the work tree, 1: below it) of the left-column separator under `pos` (window
        coordinates), or -1."""
        docks = sorted(self._left_column(), key=lambda d: d.geometry().top())
        for k, (a, b) in enumerate(zip(docks, docks[1:])):
            ga, gb = a.geometry(), b.geometry()
            if ga.left() <= pos.x() <= ga.right() and ga.bottom() < pos.y() < gb.top():
                return k
        return -1

    def mouseDoubleClickEvent(self, e):
        if self.left_separator_at(e.position().toPoint()) >= 0:   # a double click on a handle: the default split
            self.reset_left_split()
            e.accept()
            return
        super().mouseDoubleClickEvent(e)

    def small_screen(self) -> bool:
        """True on a screen lower than SMALL_HEIGHT (a 1366 x 768 laptop). LITHOCAM_SMALL_SCREEN=1 or 0 decides
        instead (screenshots, tests)."""
        import os
        force = os.environ.get("LITHOCAM_SMALL_SCREEN", "").strip()
        if force in ("0", "1"):
            return force == "1"
        scr = self.screen()
        return scr is not None and scr.availableGeometry().height() < self.SMALL_HEIGHT

    def _fit_small_screen(self) -> None:
        """On a small screen the window must fit and the 3D view keep its minimum size: the Robot panel and
        Properties share one place as tabs, and the Robot panel and the joint plot may shrink (they scroll or
        redraw smaller). Decided once, at start-up, before the window's minimum size is first used."""
        self.small_layout = self.small_screen()
        # the minimums of the small layout hold on every screen: a window started on a large screen can be made
        # as small as 1366 x 768 (the start sizes of the docks stay those of the large layout)
        rob = self.findChild(QDockWidget, "Robot panel")
        if rob is not None:
            rob.widget().setMinimumHeight(300)
        self.traj.setMinimumHeight(72)
        if self.small_layout:
            self._share_right_docks()

    def _share_right_docks(self) -> None:
        """Robot panel and Properties as tabs of one place (the small layout)."""
        rob, props = (self.findChild(QDockWidget, n) for n in ("Robot panel", "Properties"))
        if rob is None or props is None or rob.isFloating() or props.isFloating() or self.tabifiedDockWidgets(rob):
            return
        self.tabifyDockWidget(rob, props)          # Robot panel and Properties as tabs
        props.raise_()

    # dock and splitter sizes are remembered between sessions (interactive runs only: main() sets the flag)
    remember_layout = False

    def _settings(self):
        from PySide6.QtCore import QSettings
        return QSettings("lithocam", "studio")

    def _layout_key(self) -> str:
        """One saved layout per screen class: a layout left on a large screen is never forced on a small one."""
        return "layout/state_v2" + ("_small" if getattr(self, "small_layout", False) else "")

    COLOUR_KEY = "view/colour_mode"

    def set_colour_mode(self, mode: str, save: bool = True) -> None:
        """System (follows Windows), Light or Dark (studio.theme). Saved in the user's settings when the window
        remembers its layout. Colours only: no plan, no result state, no file changes."""
        theme.set_mode(mode)
        self._sync_colour_actions()
        if save and self.remember_layout:
            self._settings().setValue(self.COLOUR_KEY, mode)

    def restore_colour_mode(self) -> str:
        """The mode the user chose last (System when none was saved or the window keeps no settings)."""
        mode = "system"
        if self.remember_layout:
            v = self._settings().value(self.COLOUR_KEY, "system")
            mode = v if v in theme.MODES else "system"
        self.set_colour_mode(mode, save=False)
        return mode

    def _sync_colour_actions(self) -> None:
        for mode, a in getattr(self, "colour_actions", {}).items():
            a.setChecked(mode == theme.mode())
        act = getattr(self, "act_dark", None)
        if act is not None:
            act.blockSignals(True)
            act.setChecked(theme.is_dark())
            act.blockSignals(False)

    def _restyle(self) -> None:
        """The look changed (studio.theme): write again the texts that carry a colour. The palette, the style
        sheets and the item colours follow by themselves. Nothing is edited, generated or saved."""
        if not hasattr(self, "_tips"):
            return                                   # the window is still being built
        other = "light" if theme.is_dark() else "dark"
        self._sync_colour_actions()
        self._apply_states()
        self._update_checklist()
        strip = getattr(self, "checklist_strip", None)     # the cards keep their own: theme recolours tooltips
        if strip is not None:
            strip.refresh()
        self.props.restyle()
        for lbl in (self.robot_panel.contact, getattr(self, "leftover_legend", None)):
            if lbl is not None and lbl.text():
                lbl.setText(lbl.text().replace(theme.c("alert", other), theme.c("alert")))
        self.traj.update()

    def _restore_layout(self) -> bool:
        """The dock sizes and places the user left (window state). Qt fits the saved sizes into the window and
        keeps every minimum; on a small screen the right docks share one place again if the state split them."""
        if not self.remember_layout:
            return False
        st = self._settings().value(self._layout_key())
        if st is None or not self.restoreState(st):
            return False
        if getattr(self, "small_layout", False):
            rob, props = (self.findChild(QDockWidget, n) for n in ("Robot panel", "Properties"))
            if rob is not None and props is not None and not self.tabifiedDockWidgets(rob) \
                    and not rob.isFloating() and not props.isFloating():
                self.tabifyDockWidget(rob, props)
        return True

    def _save_layout(self) -> None:
        if self.remember_layout:
            self._settings().setValue(self._layout_key(), self.saveState())

    # ---------------------------------------------------------------- ui scaffolding
    def _dock(self, title, w, area, scroll=False):
        d = QDockWidget(title, self)
        d.setObjectName(title)
        if scroll:
            # "fit" (Properties): as wide as its page wants, so the page never scrolls sideways. Else 360 px and
            # the page scrolls (the Robot panel's jog rows want 560 px)
            sa = FitScroll() if scroll == "fit" else QScrollArea()
            sa.setWidget(w)
            sa.setWidgetResizable(True)
            if scroll != "fit":
                sa.setMinimumWidth(360)
            w = sa
        d.setWidget(w)
        self.addDockWidget(area, d)
        # Esc on a floated panel puts it back in its place. Only while it floats: docked, Esc is Cancel
        from PySide6.QtGui import QShortcut
        sc = QShortcut(QKeySequence("Esc"), d)
        sc.setContext(Qt.WidgetWithChildrenShortcut)
        sc.setEnabled(False)
        sc.activated.connect(lambda dd=d: dd.setFloating(False) if dd.isFloating() else None)
        d.topLevelChanged.connect(sc.setEnabled)
        d.esc_shortcut = sc
        return d

    def _act(self, tb, text, icon, slot, tip=""):
        a = QAction(icon, text, self)
        a.setToolTip(tip or text)
        a.triggered.connect(slot)
        tb.addAction(a)
        return a

    def _toolbars(self):
        st = self.style()
        tb = QToolBar("Station")
        tb.setObjectName("Station")
        tb.setIconSize(QSize(22, 22))
        self.addToolBar(tb)
        self._act(tb, "New", st.standardIcon(QStyle.SP_FileIcon), self._new)
        self._act(tb, "Open", st.standardIcon(QStyle.SP_DialogOpenButton), self._open)
        ex = QToolButton()
        ex.setText("Examples")
        ex.setToolTip("Open a ready-made station")
        ex.setToolButtonStyle(Qt.ToolButtonTextOnly)
        ex.setPopupMode(QToolButton.InstantPopup)
        em = QMenu(ex)
        em.addAction("Dome: raster and 5-axis finishing (built in)", self._example_dome)
        for f in sorted(_examples_dir().glob("*.lcs.json")):
            if f.name[:-len(".lcs.json")] in PULLED_EXAMPLES:
                continue                    # kept on disk, not offered in 0.1.0a3 (PULLED_EXAMPLES says why)
            title = f.name[:-len(".lcs.json")].replace("_", " ")
            try:
                import json as _json
                title = _json.loads(f.read_text(encoding="utf-8")).get("title") or title
            except Exception:   # noqa: BLE001
                pass
            em.addAction(title, lambda *_, p=str(f): self.open_station(p))
        ex.setMenu(em)
        tb.addWidget(ex)
        self._act(tb, "Save", st.standardIcon(QStyle.SP_DialogSaveButton), self._save)
        # Edit: undo and redo of the program edits (studio.undo). A button with a menu, not a menu bar: the window
        # keeps its height at 1366 x 768. The shortcuts work without opening the menu
        eb = QToolButton()
        eb.setText("Edit")
        eb.setToolTip("Undo (Ctrl+Z) and Redo (Ctrl+Y) of the program edits")
        eb.setIcon(glyph_icon("Ed", theme.c("badge_edit"), 22))
        eb.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
        eb.setPopupMode(QToolButton.InstantPopup)
        emenu = QMenu(eb)
        # the actions belong to the window (it outlives the menu and its button), the menu shows them
        self.act_undo = QAction("Undo", self)
        self.act_undo.triggered.connect(lambda *_: self.undo_edit())
        self.act_undo.setShortcut(QKeySequence("Ctrl+Z"))
        self.act_redo = QAction("Redo", self)
        self.act_redo.triggered.connect(lambda *_: self.undo_edit(redo=True))
        self.act_redo.setShortcuts([QKeySequence("Ctrl+Y"), QKeySequence("Ctrl+Shift+Z")])
        for a in (self.act_undo, self.act_redo):
            a.setEnabled(False)
            emenu.addAction(a)
            self.addAction(a)
        eb.setMenu(emenu)
        self.edit_button, self.edit_menu = eb, emenu
        tb.addWidget(eb)
        rb = QToolButton()                    # saved results and posted programs: replay without planning again
        rb.setText("Results")
        rb.setToolTip("Save the generated plan, open a saved one, or replay a posted program")
        rb.setIcon(glyph_icon("R", theme.c("badge_results"), 22))
        rb.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
        rb.setPopupMode(QToolButton.InstantPopup)
        rm = QMenu(rb)
        rm.addAction("Save result (plan and stock) ...", self._save_result)
        rm.addAction("Open result ...", self._open_result)
        rm.addAction("Replay a posted program (RAPID, KRL, URScript) ...", self._replay_posted)
        rb.setMenu(rm)
        tb.addWidget(rb)
        tb.addSeparator()
        self._act(tb, "Part", glyph_icon("STL", theme.c("badge_part"), 22), self._load_part, "Load a part (STL, mm)")
        vb = QToolButton()
        vb.setText("View")
        vb.setIcon(glyph_icon("3D", theme.c("badge_view"), 22))
        vb.setPopupMode(QToolButton.InstantPopup)
        vm = QMenu(vb)
        for name, label in (("iso", "3D"), ("top", "Top"), ("front", "Front"), ("right", "Right")):
            vm.addAction(label, lambda *_, n=name: self._view(n))
        vm.addAction("Fit all", lambda: self._view(None))
        vm.addAction("Fit part (stone and tool tip)", lambda: self.frame_part())
        vm.addAction("Fit cell (whole robot)", lambda: self.frame_cut())
        vm.addSeparator()
        vm.addAction("About lithocam and the GPU ...", self._about)
        cm = vm.addMenu("Colours")
        self.colour_group = QActionGroup(self)
        self.colour_group.setExclusive(True)
        self.colour_actions = {}
        for mode, label, tip in (("system", "System", "Follow the Windows setting"),
                                 ("light", "Light", "Light colours"), ("dark", "Dark", "Dark colours")):
            a = QAction(label, self)          # the window owns it (it outlives the menu)
            a.setCheckable(True)
            a.setToolTip(tip)
            a.triggered.connect(lambda *_, m=mode: self.set_colour_mode(m))
            self.colour_group.addAction(a)
            cm.addAction(a)
            self.colour_actions[mode] = a
        self.colour_menu = cm
        vb.setMenu(vm)
        vb.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
        ex.setIcon(glyph_icon("Ex", theme.c("badge_examples"), 22))
        ex.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
        tb.addWidget(vb)
        # one button switches Light and Dark (View > Colours also has System)
        self.act_dark = self._act(tb, "Dark", glyph_icon("Dk", theme.c("badge_view"), 22),
                                  lambda checked=False: self.set_colour_mode("dark" if checked else "light"),
                                  "Dark colours on or off (View > Colours: System follows Windows)")
        self.act_dark.setCheckable(True)
        from .scan_ui import ScanTools                   # Scan menu: load, register, compare (lithocam.scanreg)
        self.scan_tools = ScanTools(self, tb)
        from .blank_ui import BlankTools                 # Blank menu: scanned blank as stock (lithocam.scanblank)
        self.blank_tools = BlankTools(self, tb)
        from .library_ui import LibraryTools             # Robots menu: robot library browser (lithocam.robotlib)
        self.library_tools = LibraryTools(self, tb)
        tb.addSeparator()
        self.act_gizmo = self._act(tb, "Move TCP", glyph_icon("✥", theme.c("badge_tcp"), 22), self._toggle_gizmo,
                                   "Drag the tool with the mouse (T); Ctrl+T saves the position as a target")
        self.act_gizmo.setCheckable(True)
        self.act_gizmo.setShortcut(QKeySequence("T"))
        tb.addSeparator()
        a = self._act(tb, "Generate", glyph_icon("G", theme.c("badge_generate"), 22), self._simulate,
                      "{}: the program's toolpaths and robot motion".format(self.NEXT_GENERATE))
        a.setShortcut(QKeySequence("F5"))
        self.act_generate = a
        # Cancel a running Generate (SP3): enabled only while one runs; nothing changes on screen when cancelled
        # Cancel (Esc): stops the running operation that began last (Generate, the stock run, the process check,
        # the model evaluation). Off when nothing runs or what runs cannot be stopped; the tooltip says which.
        self.act_cancel = self._act(tb, "Cancel", glyph_icon("X", theme.c("badge_cancel"), 22), self._cancel_any,
                                    "Cancel the running operation (Esc)")
        self.act_cancel.setShortcut(QKeySequence("Esc"))
        self.act_cancel.setEnabled(False)
        self._post_act = self._act(tb, "Post", glyph_icon("PP", theme.c("badge_post"), 22), self._post,
                                   "Write the robot program (Ctrl+P)")
        self._post_act.setShortcut(QKeySequence("Ctrl+P"))
        self.act_post = self._post_act
        # the controller language beside Post: in this toolbar it stays in view at 1366 x 768 (at the end of the
        # Machining toolbar it went behind the overflow arrow)
        self.post_box = CurrentWidthCombo()
        self.post_box.setToolTip("Controller language of the posted program; only the cell's own controller and "
                                 "the neutral CL text are offered")
        self.post_box.setAccessibleName("Post as")
        tb.addWidget(self.post_box)
        # why Generate or Post is off, in words beside them (window.machine.allowed); the tooltip repeats it
        self.why_label = QLabel("")
        self.why_label.setObjectName("action_reasons")
        self.why_label.setAccessibleName("Why Generate or Post is off")
        self.why_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.why_label.setContentsMargins(8, 0, 8, 0)
        # a click on a Post reason opens the matching Problems row (open_post_reason)
        self._why_click = _ClickFilter(self.open_post_reason, self.why_label)
        self.why_label.installEventFilter(self._why_click)
        tb.addWidget(self.why_label)
        # the toolbar lays the label out again when a station opens (the Turntable box, the Post languages): the words
        # are chosen again for the width it then has (the visible journey saw 270 px of text in 171 px, 2026-12-05)
        self._why_refit = _RefitOnResize(self._fit_why_label, self.why_label)
        self.why_label.installEventFilter(self._why_refit)
        self.post_box.installEventFilter(self._why_refit)
        tb.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
        # teaching shortcuts without toolbar buttons (the robot panel has the buttons)
        for key, slot in (("J", lambda: self._teach("movej")), ("L", lambda: self._teach("movel")),
                          ("Ctrl+T", lambda: self._save_target())):
            sc = QAction(self)
            sc.setShortcut(QKeySequence(key))
            sc.triggered.connect(slot)
            self.addAction(sc)

        mt = QToolBar("Machining")
        mt.setObjectName("Machining")
        mt.setIconSize(QSize(22, 22))
        mt.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.addToolBarBreak()
        self.addToolBar(mt)
        self._act(mt, "Setup", glyph_icon("S", theme.c("cat_setup"), 22), lambda: self._add_step("setup"),
                  "Setup: work frame, stock, table angle and tool tilt")
        self._op_buttons = []
        for cat, colour in catalog.CATEGORIES:
            if cat in ("Robot", "Setup"):
                continue
            b = QToolButton()
            b.setText(cat)
            b.setIcon(glyph_icon(cat[:2], colour, 22))
            b.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
            b.setPopupMode(QToolButton.InstantPopup)
            b.setMenu(QMenu(b))
            mt.addWidget(b)
            self._op_buttons.append((cat, b))
        self.roadmap_box = QCheckBox("Show roadmap")
        self.roadmap_box.setToolTip("Also list operations that have no toolpath generator yet")
        self.roadmap_box.toggled.connect(lambda *_: self._fill_operations())
        mt.addWidget(self.roadmap_box)
        mt.addSeparator()
        self.stock_box = QCheckBox("Stock")
        self.stock_box.setToolTip("Cut a voxel (SDF) stock along the simulated robot motion after each simulation; "
                                  "the bar then shows the stock as cut up to that sample")
        self.stock_box.toggled.connect(self._toggle_stock)
        mt.addWidget(self.stock_box)
        # leftover colour map on the part (lithocam.leftovermap): the stage whose tolerance the bands are read
        # against; no stage is preselected
        self.leftover_box = QComboBox()
        self.leftover_box.addItem("Leftover map: off", "")
        from .tolerance import STAGES as _STAGES
        for _s in _STAGES:
            self.leftover_box.addItem("Leftover vs {}".format(_s), _s)
        self.leftover_box.setToolTip("Colour the part by the stock left on it after the stock run: within the "
                                     "stage tolerance, stock remaining in steps, gouges in magenta. Needs the "
                                     "Stock run of the generated program. The legend is in the Leftover tab")
        self.leftover_box.currentIndexChanged.connect(lambda *_: self._leftover_changed())
        self.leftover = None                 # lithocam.leftovermap.LeftoverMap being shown
        self._leftover_rows = []             # its rows for the Issues list
        mt.addWidget(self.leftover_box)
        self.act_process = self._act(mt, "Process check", glyph_icon("F", theme.c("badge_process"), 22), self._process_check,
                                     "Forces, robot deflection, wire bow and a voxel FEA strength check of the cut "
                                     "stock")
        self.act_sheet = self._act(mt, "Setup sheet", glyph_icon("Sh", theme.c("badge_tools"), 22), self._setup_sheet,
                                   "Write a Markdown sheet of the generated program: tool, feed, spindle, path "
                                   "lengths, time and, with the Stock box on, the removed volume per step")
        self._tips = {a: a.toolTip() for a in (self.act_generate, self.act_cancel, self._post_act, self.act_process,
                                               self.act_sheet)}
        self.collisions = QCheckBox("Check collisions")
        try:
            import tesseract_robotics  # noqa: F401
            self.collisions.setChecked(True)
            self.collisions.setToolTip("Plan with all IK branches and check collisions on the cell meshes "
                                       "(Tesseract); slower")
        except ImportError:
            self.collisions.setEnabled(False)
            self.collisions.setToolTip("pip install tesseract-robotics to plan with collision checks")
        mt.addWidget(self.collisions)
        self.table_box = QCheckBox("Turntable")
        self.table_box.toggled.connect(self._toggle_table)
        mt.addWidget(self.table_box)
        self._fill_operations()
        # Tab reaches the toolbars too (Qt leaves tool buttons out of the Tab order); Fusion draws their focus
        for bar in (tb, mt):
            for b in bar.findChildren(QToolButton):
                if b.focusPolicy() == Qt.NoFocus:
                    b.setFocusPolicy(Qt.TabFocus)

    DIALECT_NAMES = {"urscript": "Universal Robots URScript", "krl": "KUKA KRL", "rapid": "ABB RAPID",
                     "gcode": "ISO G-code (CNC machine file)", "cl": "Neutral CL (test)"}
    GENERATING = {"wire_ruled", "disc_cut", "disc_comb", "disc_ruled", "polish"}

    def _ready(self, spec) -> bool:
        """An operation that produces motion or a real record (not only a comment)."""
        if spec.status == "done":
            return True
        return spec.status == "partial" and (spec.id in cam.GENERATORS or spec.id in self.GENERATING)

    def _fill_operations(self):
        """Machining menus and the palette list the operations that work; the rest only with 'Show roadmap'."""
        allp = self.roadmap_box.isChecked()
        for cat, b in self._op_buttons:
            m = b.menu()
            m.clear()
            for s in catalog.steps_in(cat):
                if not (allp or self._ready(s)):
                    continue
                tag = "" if self._ready(s) else "  (roadmap)"
                a = m.addAction(step_icon(s), s.label + tag)
                a.triggered.connect(lambda *_, sid=s.id: self._add_step(sid))
            b.setEnabled(not m.isEmpty())
        while self.palette.count():
            w = self.palette.widget(0)
            self.palette.removeItem(0)
            w.deleteLater()
        for cat, _ in catalog.CATEGORIES:
            specs = [s for s in catalog.steps_in(cat) if allp or self._ready(s)]
            if not specs:
                continue
            lst = PaletteList(specs)
            lst.itemDoubleClicked.connect(lambda it: self._add_step(it.data(ROLE)))
            self.palette.addItem(lst, cat)

    def _fill_dialects(self):
        native = program.ROBOTS[self.station.robot][2]
        self.post_box.blockSignals(True)
        self.post_box.clear()
        for d in (native, "gcode", "cl"):
            self.post_box.addItem(self.DIALECT_NAMES.get(d, d), d)
        gen = None
        if controller.needs_generation(native):
            gen = controller.of_station(self.station).get("generation")
        for d in posts_compat.for_generation(native, gen):   # plug-in posts of the same family and generation
            self.post_box.addItem("Plug-in: " + posts_compat.info(d).label(), d)
        self.post_box.setCurrentIndex(0)
        self.post_box.blockSignals(False)

    # ---------------------------------------------------------------- operation states (studio.states)
    # The machine is the single source of truth for what runs and which result counts. These attributes are
    # read-only views of it, kept because other modules and tests read them.
    @property
    def expansion(self):
        """The plan on screen (program.Expansion), None before a Generate."""
        return self._expansion

    @expansion.setter
    def expansion(self, ex):
        """Assigned from outside (a script, a test): the machine is told; nothing else on screen changes."""
        self._expansion = ex
        if ex is None:
            if not self.machine.is_in(SM.Result, SM.Result.NONE):
                self._fire(SM.Event.RESULT_DROPPED)
            return
        self._fire(SM.Event.RESULT_ADOPTED)
        if getattr(ex, "has_errors", False):
            self._fire(SM.Event.RESULT_HAS_ERRORS)
        self._sync_states()

    @property
    def stock_run(self):
        """The stock run of the plan on screen (process.StockRun), or None."""
        return self._stock_run

    @stock_run.setter
    def stock_run(self, run):
        if run is None:
            self._fire(SM.Event.STOCK_CLEARED)
            return
        self._stock_run = run
        self._fire(SM.Event.STOCK_LOADED)

    @property
    def _gen_busy(self):
        """(program name, start time) of the Generate in flight, else None."""
        f = self._gen_flight
        if f is None or self.machine.is_in(SM.Generate, SM.Generate.IDLE, SM.Generate.PREPARING):
            return None
        return f["name"], f["t0"]

    @property
    def _stock_busy(self) -> bool:
        return self.machine.is_in(SM.Stock, SM.Stock.RUNNING, SM.Stock.CANCELLING)

    def allowed(self, action) -> tuple:
        """(True, "") or (False, the reason in plain words) for a states.Action or its name ("POST")."""
        return self.machine.allowed(SM.Action[action] if isinstance(action, str) else action)

    def _fire(self, event, payload=None, quiet=False):
        """Give one event to the machine, run the actions it returns, say what it says. Returns the Outcome; a
        refusal changes nothing and says nothing here (the caller words it)."""
        out = self.machine.fire(event)
        if out.refused:
            return out
        if event in (SM.Event.PART_REPLACED, SM.Event.TOOLS_REPLACED):
            self._undo_reset_due = True      # an undo across them would restore a path, not the content
        prev, self._payload = self._payload, payload
        try:
            for a in out.actions:
                getattr(self, "_act_" + a.name.lower())()
        finally:
            self._payload = prev
        if hasattr(self, "log"):
            if not quiet:
                for t in out.says:
                    self.say(t)
            for t in out.impossible:
                self.say("Internal state error (please report it): " + t)
        if out.changes:
            if any(r is not SM.Jog for r in out.changes):
                self._post_refusal = ""
            self._apply_states()
        if event in (SM.Event.PART_REPLACED, SM.Event.TOOLS_REPLACED):
            self._undo_note()                # the lists start again now (the Edit menu says so at once)
        return out

    @staticmethod
    def _panel_stopping(op):
        """The panel row of an operation that was told to stop reads Stopping until the worker has stopped."""
        if op is not None and getattr(op, "state", "") == getattr(op, "RUNNING", None):
            op.state = op.CANCELLING
            op.version += 1

    def _act_set_gen_cancel(self):
        if self._expander is not None:
            self._expander.cancel.set()
        self._panel_stopping(self._gen_progress)

    def _act_drop_gen_start(self):
        self._gen_wait = None

    def _act_set_stock_cancel(self):
        if self._stock_worker is not None:
            self._stock_worker.cancel.set()
        self._panel_stopping(self._stock_progress)

    def _act_set_process_cancel(self):
        if self._process_worker is not None:
            self._process_worker.cancel.set()
        self._panel_stopping(self._process_progress)

    def _act_abandon_process(self):
        """The stock run a check works on is gone: the worker is told to stop and its reply no longer counts."""
        wk, self._process_worker = self._process_worker, None
        if wk is not None:
            wk.cancel.set()
        self._process_run += 1
        pp, self._process_progress = self._process_progress, None
        self.progress_panel.end(pp, "cancel", note="The stock run changed. This check was dropped.")

    def _act_clear_process(self):
        self.process_report = None
        if hasattr(self, "process_text"):
            self.process_text.setPlainText(self.PROCESS_HINT)

    def _act_clear_stock(self):
        self._do_clear_stock()

    def _act_clear_result(self):
        """The plan goes from the screen (the station was replaced or the robot changed)."""
        self._expansion = None
        self._expanded_prog = None
        self._posted_key = None
        self.btn_play.setChecked(False)
        self.sim_q = np.zeros((0, 6))
        self.sim.blockSignals(True)
        self.sim.setRange(0, 0)
        self.sim.blockSignals(False)
        self.sim_label.setText("no simulation")
        self.view.set_path(None, None)
        self.view.set_pieces([], self.station.work_frame())
        self.output.setPlainText("")

    def _act_install_result(self):
        self._install_result(*self._payload)

    def _act_install_stock(self):
        self._install_stock(self._payload)

    def _act_install_process(self):
        self._install_process(self._payload)

    def _act_ask_process_constants(self):
        QTimer.singleShot(0, self._process_dialog)      # after the stock run's own end is on screen

    def _sync_states(self):
        """Compare the plan's key with the station and program on screen and tell the machine when they stopped or
        started to match (an edit, an edit undone). Called after every edit and before every decision."""
        ex, prog = self._expansion, self._expanded_prog
        m = self.machine
        if ex is not None and prog is not None and getattr(ex, "key", ""):
            same = ex.key == program.station_key(self.station, prog, bool(getattr(ex, "collisions", False)))
            if not same and m.is_in(SM.Result, SM.Result.FRESH, SM.Result.BLOCKED):
                self._fire(SM.Event.INPUTS_EDITED)
                self.say("The program changed since it was generated: the result on screen is no longer current. "
                         "Generate again (F5) before posting.")
            elif same and m.is_in(SM.Result, SM.Result.STALE) and m.is_in(SM.Undo, SM.Undo.CLEAN):
                # (after an Undo or Redo the result stays changed: the machine ignores the match, so it is not
                # offered, and nothing is said)
                self._fire(SM.Event.INPUTS_RESTORED)
                self.say("The program matches the result on screen again.")
        if self._saved_json is not None:                 # the station file: changed since it was saved?
            D = SM.Document
            dirty = self.station.to_json() != self._saved_json
            if dirty != m.is_in(D, D.CHANGED):
                self._fire(SM.Event.DOC_CHANGED if dirty else SM.Event.DOC_SAVED, quiet=True)
        self._apply_states()

    def _mark_saved(self):
        """The station on screen is the saved one (opened, made new, or written to its file)."""
        self._saved_json = self.station.to_json()
        self._sync_states()

    def _discard_ok(self, what: str) -> bool:
        """Before unsaved changes are lost (New, Open, closing): ask. True = go on."""
        self._sync_states()
        if not self.ask_before_discard or self.machine.is_in(SM.Document, SM.Document.SAVED):
            return True
        return self._confirm("Unsaved changes", "The station has changes that are not saved. {} and lose them?\n"
                             "(No keeps the station; Save writes it.)".format(what))

    def _show_progress(self):
        """The chip in the status bar: bring the progress panel back on screen."""
        pp = self.progress_panel
        if hasattr(pp, "setVisible") and pp.current() is not None:
            pp.setVisible(True)
            pp.refresh(force=True)

    def _cancel_confirmed(self, region) -> bool:
        """Cancel asks first once the job has run longer than CANCEL_CONFIRM_S: a long job is not thrown away by one
        key press. True = cancel it."""
        import os
        import time
        try:
            limit = float(os.environ.get("LITHOCAM_CANCEL_CONFIRM_S", self.CANCEL_CONFIRM_S))
        except ValueError:
            limit = self.CANCEL_CONFIRM_S
        op = {SM.Generate: self._gen_progress, SM.Stock: self._stock_progress,
              SM.Process: self._process_progress}.get(region)
        ran = op.elapsed() if op is not None and hasattr(op, "elapsed") else 0.0
        if limit <= 0 or ran < limit:
            return True
        from .progress_ui import fmt_duration
        return self._confirm("Cancel", "{} has run for {}. Cancel it? Its work so far is lost; the previous result "
                             "stays.".format(SM.REGION_TITLES[region], fmt_duration(ran)))

    def post_gate(self) -> dict:
        """What Post would do now, without doing it: {"state": "ready" | "check" | "blocked", "asks": [...],
        "why": text}. ready = it posts without a question; check = it asks for a recorded Yes (each entry of
        "asks" is one question); blocked = it refuses, "why" says why. It reads the conditions Post applies and
        changes none of them."""
        m, ex = self.machine, self._expansion
        ok, why = m.allowed(SM.Action.POST)
        if ex is None or not ok:
            return {"state": "blocked", "asks": [], "why": why or "There is no result yet. Generate first (F5)."}
        dialect = self.post_box.currentData()
        from .cell_setup import CELL_FIELDS as _CF
        key = (id(ex), dialect, getattr(self, "leftover", None) is None, repr(getattr(self.station, "controller", None)),
               controller.robot_default_generation(getattr(self.station, "robot", "")),
               getattr(ex, "unreachable", 0), bool(getattr(ex, "collisions", False)),
               self.gcode_machine, repr([getattr(self.station, f, None) for f in _CF]),
               repr(getattr(self.station, "cell_setup", None)))
        if self._gate_cache is not None and self._gate_cache[0] == key:
            return dict(self._gate_cache[1])
        from .. import leftovermap as _LM
        chk = _LM.post_gate(getattr(self, "leftover", None))
        asks, out = [], None
        if chk["blocks"]:
            out = {"state": "blocked", "asks": [], "why": chk["message"].replace("not posted: ", "", 1)}
        else:                                       # every dialect, G-code included, goes through the post gate
            if getattr(ex, "unreachable", 0):
                asks.append("{:,} points are out of reach or touching".format(ex.unreachable))
            if not getattr(ex, "collisions", False):
                asks.append("the plan was made without a collision check")
            try:
                recs = program.gate_records(self.station, ex, True, True, self._tools())
                if dialect in ("krl", "rapid", "fanuc") and not posts_compat.is_post(dialect):
                    unknown = program.unknown_payload_tools(recs)
                    if unknown:
                        asks.append("the weight of tool {} is not known: a placeholder is posted".format(
                            ", ".join(unknown)))
                    cogs = program.placeholder_cog_tools(recs)
                    if cogs:
                        asks.append("the centre of gravity of tool {} is a placeholder".format(", ".join(cogs)))
                    prof = controller.of_station(self.station)
                    if controller.uses_limits(dialect) and controller.generation_missing(prof):
                        # lithocam's writer refuses it (controller.resolve in program.write_checked): Post asks
                        # the questions above first (they stay in "asks"), then refuses. The same condition as
                        # postchecks.post_checks; the gate itself is unchanged
                        msg = controller.generation_message(prof)
                        out = {"state": "blocked", "asks": list(asks), "why": msg[:1].upper() + msg[1:] + "."}
                    elif controller.needs_ack(prof, dialect):
                        asks.append("the controller limits are not verified")
            except program.PostRefused as e:
                pl_ = getattr(e, "place", None)
                if pl_ and pl_[0] == "cell":
                    # the cell setup checklist refuses the machine post (an item to enter or teach): blocked, in the
                    # checklist's words, as postchecks says it (audit 2026-12-06 round 2); Post still offers SIMULATION
                    # ONLY when the item allows it. The questions Post meets first (out of reach, no collision check)
                    # stay in "asks", as for the controller generation: a cell of EXAMPLE values (owner 2026-12-06)
                    # dropped them, and the checklist's row 8 said Ready on a plan made without a collision check
                    out = {"state": "blocked", "asks": list(asks), "why": str(e).replace("not posted: ", "", 1)}
                elif getattr(e, "sim_only", False):     # required cell data not entered (cable, E1, body clearance)
                    # Post asks: enter the data, or post SIMULATION ONLY (owner 2026-12-04, 2026-12-05); any other
                    # refusal behind it still blocks
                    what = ", ".join({"cable": "no cable allowance", "e1": "no turntable E1 data",
                                      "body_clearance": "no body clearance"}.get(m[0], m[0])
                                     for m in program.cell_data_missing(self.station))
                    what = ("{} is entered: enter it, or post SIMULATION ONLY".format(what) if what else
                            "the plan was made with a simulation placeholder: generate it again, or post SIMULATION "
                            "ONLY")
                    try:
                        recs = program.gate_records(self.station, ex, True, True, self._tools(), cable_sim_only=True)
                        out = {"state": "check", "asks": asks + [what], "why": ""}
                        out["why"] = "Post will ask: " + "; ".join(out["asks"]) + "."
                        # the questions after it and a refusal behind them, as Post meets them (journeys D4: the
                        # checklist said "Post will ask" and Post then refused for the controller generation)
                        if dialect in ("krl", "rapid") and not posts_compat.is_post(dialect):
                            unknown = program.unknown_payload_tools(recs)
                            if unknown:
                                out["asks"].append("the weight of tool {} is not known: a placeholder is "
                                                   "posted".format(", ".join(unknown)))
                            prof = controller.of_station(self.station)
                            if controller.uses_limits(dialect) and controller.generation_missing(prof):
                                msg = controller.generation_message(prof)
                                out = {"state": "blocked", "asks": list(out["asks"]),
                                       "why": msg[:1].upper() + msg[1:] + "."}
                            else:
                                out["why"] = "Post will ask: " + "; ".join(out["asks"]) + "."
                    except program.PostRefused as e2:
                        out = {"state": "blocked", "asks": [], "why": str(e2).replace("not posted: ", "", 1)}
                    except Exception as e3:   # noqa: BLE001 - as below: a plan without records; Post will say
                        out = {"state": "check", "asks": asks + [
                            what,
                            "Post could not be checked ahead: {}".format(e3)], "why": ""}
                        out["why"] = "Post will ask: " + "; ".join(out["asks"]) + "."
                else:
                    out = {"state": "blocked", "asks": [], "why": str(e).replace("not posted: ", "", 1)}
            except Exception as e:   # noqa: BLE001 - an outside-made plan without records: Post will say
                out = {"state": "check", "asks": ["Post could not be checked ahead: {}".format(e)], "why": ""}
        if out is None:
            out = {"state": "check" if asks else "ready", "asks": asks,
                   "why": "Post will ask: " + "; ".join(asks) + "." if asks else ""}
        self._gate_cache = (key, dict(out))
        return out

    # mark: (colour token, glyph); "" = the normal text colour
    MARKS = {"ready": ("state_ready", "\u2714"), "check": ("state_check", "!"), "blocked": ("", "\u2718"),
             "running": ("", "\u25b8"), "finished": ("state_ready", "\u2714"), "cancelled": ("", "\u2013"),
             "none": ("", "\u00b7")}

    @classmethod
    def state_html(cls, mark: str, word: str, text: str = "") -> str:
        """A state as a mark and a word (never colour alone), then the fact and the way forward."""
        colour, glyph = cls.MARKS.get(mark, cls.MARKS["none"])
        colour = theme.c(colour) if colour else ""
        head = "{} {}".format(glyph, word) if word else ""
        if colour:
            head = "<span style='color:{}'><b>{}</b></span>".format(colour, head)
        elif head:
            head = "<b>{}</b>".format(head)
        return (head + ("&nbsp; " + text if text else "")).strip()

    def _apply_states(self):
        """Bring every control that depends on the operation states up to the machine: enabled or not, and the
        reason in words (beside Generate and Post, and in each tooltip)."""
        if not hasattr(self, "_tips") or not hasattr(self, "busy_label"):
            return                                   # the window is still being built
        m, A = self.machine, SM.Action
        why_lines = []
        for act, action, name in ((self.act_generate, A.GENERATE, "Generate"), (self._post_act, A.POST, "Post"),
                                  (self.act_process, A.PROCESS_CHECK, "Process check"),
                                  (self.act_sheet, A.SETUP_SHEET, "Setup sheet")):
            ok, why = m.allowed(action)
            act.setEnabled(ok)
            act.setToolTip(self._tips[act] if ok else "{}\n{} is off: {}".format(self._tips[act], name, why))
            if not ok and action in (A.GENERATE, A.POST):
                why_lines.append("{} is off: {}".format(name, why))
        if self._post_refusal and self._post_act.isEnabled():
            # the last Post was refused by the post gate: say so here, with the cross mark and the normal text colour
            why_lines.append("✘ " + self._post_refusal)
        elif self._post_act.isEnabled():
            # Post is on but the post gate would refuse the result (window.post_gate: read only, cached): the short
            # reason before Post is pressed (owner's UI review, task 100). A click opens the Problems row
            try:
                g = self.post_gate()
            except Exception:   # noqa: BLE001 - a reason that cannot be read never breaks the toolbar
                g = None
            if g is not None and g.get("state") == "blocked" and g.get("why"):
                why_lines.append("{}: {}".format(self.WILL_REFUSE, " ".join(str(g["why"]).split())))
            elif g is not None and g.get("state") == "check" and g.get("why"):
                why_lines.append(" ".join(str(g["why"]).split()))
        self._why_full = "\n".join(why_lines)
        has_post = any(ln.startswith(self.POST_REASON_HEADS) for ln in why_lines)
        self.why_label.setCursor(Qt.PointingHandCursor if has_post else Qt.IBeamCursor)
        self._fit_why_label()
        target = m.cancel_target()
        # the simulation's Play: on only once there is a result to play (owner's UI review, task 100)
        ok_play, why_play = m.allowed(A.PLAY)
        self.btn_play.setEnabled(ok_play or self.btn_play.isChecked())
        self.btn_play.setToolTip("Play the simulation (or drag the bar)" if ok_play else
                                 "Play is off: {}".format(why_play))
        self.act_cancel.setEnabled(target is not None)
        self.act_cancel.setToolTip("Cancel: {} (Esc)".format(SM.REGION_TITLES[target[0]]) if target is not None else
                                   "{}\nCancel is off: {}".format(self._tips[self.act_cancel], m.cancel_reason()))
        gen = m.state(SM.Generate)
        f = self._gen_flight
        busy = gen is not SM.Generate.IDLE
        self.act_generate.setText("Generating ..." if busy else "Generate")
        working = [r for r in m.working() if r is not SM.Jog]
        names = []
        for r in working:
            names.append({SM.Generate.PREPARING: "Generate waits for a detection",
                          SM.Generate.CANCELLING: "Stopping Generate"}.get(
                              gen, "Generating '{}'".format(f["name"] if f else "")) if r is SM.Generate
                         else SM.REGION_TITLES[r])
        self.busy_label.setText("\u25b8 " + ", ".join(names) + " ...")
        self.busy_label.setVisible(bool(working))
        self._undo_refresh()                         # the Edit menu: off with its reason while something works
        mark, word, text = SM.WORDS[m.state(SM.Result)]
        prog = self._expanded_prog
        bits = ["Result{}: ".format(" of '{}'".format(prog.name) if prog is not None and self._expansion is not None
                                    else "") + self.state_html(mark, word, text)]
        dirty = m.is_in(SM.Document, SM.Document.CHANGED)
        name = Path(getattr(self, "_station_path", "") or "").name
        self.setWindowTitle("lithocam studio{}{}".format(" - " + name if name else "",
                                                          " (not saved)" if dirty else ""))
        if hasattr(self, "bottom_tabs") and self._tab_now(self.issues) is self.issues:
            self.bottom_tabs.setTabToolTip(self.bottom_tabs.indexOf(self.issues), "Issues of the result on screen"
                                           + (": program '{}'".format(prog.name) if prog is not None else ""))
        for region, title in ((SM.Stock, "Stock run"), (SM.Process, "Process check")):
            mk, wd, tx = SM.WORDS[m.state(region)]
            if mk != "none":
                bits.append("{}: {}".format(title, self.state_html(mk, wd)))
                self.state_label.setToolTip(tx)
        if m.is_in(SM.Post, SM.Post.POSTED) and m.is_in(SM.Result, SM.Result.FRESH):
            bits.append(self.state_html("finished", "Posted"))
        self.state_label.setText(" &nbsp;|&nbsp; ".join(bits))
        # the state words whole: the status bar's message gives way (it has its tooltip), not the state (the visible
        # journey op:movej saw 369 px of state in 364 px, 2026-12-05)
        self.state_label.setMinimumWidth(self.state_label.sizeHint().width())
        self._refresh_step_notes()
        if hasattr(self, "bottom_tabs"):
            i = self.bottom_tabs.indexOf(self._tab_now(self.process_text))
            if i >= 0:
                self.bottom_tabs.setTabText(i, "Process (before your edit)" if m.is_in(SM.Process, SM.Process.STALE)
                                            else "Process")
        self.states_changed.emit()

    def _say_ready(self):
        """One line when start-up has finished: what is loaded and whether the jog collision check works."""
        if self._ready_said:
            return
        self._ready_said = True
        import time
        from .progress_ui import fmt_duration
        st = self.station
        part = Path(st.part_path).name if st.part_path else ("the demo dome" if self.part_tris is not None else "none")
        jog = SM.WORDS[self.machine.state(SM.Jog)][1] if self.robot_panel.jog_check.isChecked() else "off"
        text = "Ready. {}, {:,} tools, part: {}. Jog collision check: {}. Start-up took {}.".format(
            program.ROBOTS[st.robot][0], len(self.tool_lib), part, jog,
            fmt_duration(time.monotonic() - self._t_start))
        op, self._start_op = getattr(self, "_start_op", None), None
        if op is not None:
            self.progress_panel.end(op, summary=text)
        self.say(text)

    def _prune_threads(self):
        """Forget the worker threads that have finished (their plans and station copies with them)."""
        keep = []
        for th, wk in self._threads:
            if th.isFinished():
                th.deleteLater()
            else:
                keep.append((th, wk))
        self._threads = keep

    def _cancel_any(self):
        """Cancel (Esc, the toolbar button): stop the running operation that began last. Returns True when one was
        told to stop."""
        target = self.machine.cancel_target()
        if target is None:
            self.statusBar().showMessage("Cancel: " + self.machine.cancel_reason(), 6000)
            return False
        region = target[0]
        if not self._cancel_confirmed(region):
            return False
        if region is SM.Model:
            self.modeller.cancel()
            return True
        return {SM.Generate: self._cancel_generate, SM.Stock: self._cancel_stock,
                SM.Process: self._cancel_process}[region]()

    def _model_event(self, name: str):
        """The model controller (studio.model_ui) reports what its evaluation and detection do."""
        ev = SM.Event[name]
        if ev is SM.Event.CANCEL_MODEL and not self.machine.is_in(SM.Model, SM.Model.EVALUATING):
            return
        self._fire(ev, quiet=True)

    def _part_replaced(self):
        """The part on screen is another one (a file, a model evaluation): a result made for the old one is
        outdated, its stock run goes, a Generate in flight is cancelled."""
        self._fire(SM.Event.PART_REPLACED)
        self._update_checklist()

    # ---------------------------------------------------------------- the panel contract (studio.panels)
    def replace_tab(self, old_title: str, widget, where: str = "bottom", new_title: Optional[str] = None) -> int:
        """Put `widget` in the place of the tab whose title starts with `old_title` (the Issues tab reads
        "Issues (3)"). The old widget stays alive and filled (window.replaced_tabs[old_title]); the window shows
        the new one wherever it showed the old one. Returns the tab index, -1 when no such tab exists."""
        tabs = self.objects_tabs if where == "objects" else self.bottom_tabs
        for i in range(tabs.count()):
            if tabs.tabText(i).startswith(old_title):
                old = tabs.widget(i)
                title, icon = tabs.tabText(i), tabs.tabIcon(i)
                current = tabs.currentIndex() == i
                tabs.removeTab(i)
                old.setParent(self)
                old.hide()
                tabs.insertTab(i, widget, icon, new_title or title)
                if current:
                    tabs.setCurrentIndex(i)
                self.replaced_tabs[old_title] = old
                self._tab_alias[id(old)] = widget
                return i
        return -1

    def _tab_now(self, widget):
        """The widget that stands in the tab of `widget` now (itself unless replace_tab replaced it)."""
        alias = getattr(self, "_tab_alias", {})
        while id(widget) in alias:
            widget = alias[id(widget)]
        return widget

    def show_tab(self, widget) -> None:
        """Bring the tab of `widget` (or of the panel that replaced it) to the front."""
        w = self._tab_now(widget)
        for tabs in (self.bottom_tabs, self.objects_tabs):
            if tabs.indexOf(w) >= 0:
                tabs.setCurrentWidget(w)

    def show_problems(self) -> None:
        """Open the list of problems: a tab named Problems when a panel added one, else the Issues tab."""
        for i in range(self.bottom_tabs.count()):
            if self.bottom_tabs.tabText(i).startswith("Problems"):
                self.bottom_tabs.setCurrentIndex(i)
                p = self.bottom_tabs.widget(i)
                if callable(getattr(p, "reveal", None)):     # back to the row the user was on, in view
                    p.reveal()
                return
        self.show_tab(self.issues)

    def issues_rows(self) -> List[tuple]:
        """The rows of the Issues tab as data: (severity, text, 0-based step or None). The model's rows, the
        leftover map's rows, then the plan's (app.issue_rows)."""
        return (self.modeller.issue_rows() + list(getattr(self, "_leftover_rows", [])) +
                issue_rows(getattr(self, "_issues_ex", None)))

    def checklist_rows(self) -> List[dict]:
        """The nine "Part to program" steps as data, in order. Each row: key, text, state (True done, False needs a
        look, None to do), mark ("ready", "check", "none"), word ("Ready", "Check", "To do"), reason (why it is
        not done, "" when done), jump (a callable that takes the user there). The conditions are the window's."""
        return [dict(r) for r in getattr(self, "_checklist_rows", [])]

    def set_checklist_hook(self, fn) -> None:
        """fn(rows) -> rows: a panel may change the text, word, reason and jump of the rows, or add rows after
        them, before the list is filled. The nine keys and their states stay the window's. None removes it."""
        self._checklist_hook = fn
        self._update_checklist()

    # ---------------------------------------------------------------- the reasons beside Generate and Post
    def _fit_why_label(self) -> None:
        """The reasons beside Generate and Post never go behind the toolbar's overflow arrow: each line is cut to
        the room left after the Post language, with "..." at the end; the full text is the tooltip and, when it is
        cut, also goes to the status bar."""
        lab = getattr(self, "why_label", None)
        if lab is None:
            return
        full = getattr(self, "_why_full", "")
        tb = lab.parentWidget()
        room = 360
        if tb is not None and self.post_box.parentWidget() is tb and self.post_box.isVisible():
            room = tb.width() - self.post_box.geometry().right() - 12 - \
                tb.style().pixelMetric(QStyle.PM_ToolBarExtensionExtent)
        room = max(160, room)
        inner = room - lab.contentsMargins().left() - lab.contentsMargins().right() - 4
        fm = lab.fontMetrics()
        lines = [self.why_pointer(t, lambda s: fm.horizontalAdvance(s) <= inner) for t in full.splitlines()]
        shown = "\n".join(lines)
        lab.setMaximumWidth(room)
        if lab.text() != shown:
            lab.setText(shown)
        has_post = any(t.startswith(self.POST_REASON_HEADS) for t in full.splitlines())
        lab.setToolTip(full + ("\n\nClick: open the matching row in the Problems tab." if has_post else ""))
        if lab.isHidden() and tb is not None and tb.layout() is not None:
            # the toolbar hid the label behind its overflow arrow when it was too wide (a reason set while the window
            # was hidden is cut to the 360 px guess). A hidden widget's new size does not reach its parent's layout
            # (QWidget::updateGeometry skips it), so the toolbar kept it hidden after it was cut to fit: lay the
            # toolbar out again, which shows it once it fits (seen on Linux, whose fonts are wider, 2026-11-28)
            tb.layout().invalidate()
        # a cut "Post will refuse" or "Post will ask" line does not take the status bar: its tooltip and click have it whole
        cut = any(s != t for s, t in zip(lines, full.splitlines())
                  if not t.startswith((self.WILL_REFUSE, self.WILL_ASK)))
        if cut and full != getattr(self, "_why_said", ""):
            self.statusBar().showMessage(full.replace("\n", "   "), 20000)
        self._why_said = full if cut else ""

    WILL_REFUSE = "Post will refuse"
    WILL_ASK = "Post will ask"
    POST_REASON_HEADS = ("Post is off", WILL_REFUSE, WILL_ASK, "\u2718 Not posted")

    def open_post_reason(self):
        """A click on the reason beside Post (owner's UI review, task 100): the Problems tab in front with its first
        Blocked row selected and open, as after a refused Post (problems_ui.reveal_first_blocked). Does nothing
        when the label holds no Post reason. Returns the row's card, or None."""
        if not any(ln.startswith(self.POST_REASON_HEADS) for ln in getattr(self, "_why_full", "").splitlines()):
            return None
        pp = getattr(self, "problems_panel", None)
        if pp is None or not callable(getattr(pp, "reveal_first_blocked", None)):
            self.bottom_tabs.setCurrentWidget(self._tab_now(self.issues))
            return None
        if callable(getattr(pp, "refresh", None)):
            pp.refresh(True)
        card = pp.reveal_first_blocked()
        if card is None:                     # no Blocked row: the tab itself, which says what is listed
            from . import cost_look as LK
            LK.show_panel(self, pp)
        return card

    def why_pointer(self, line: str, fits) -> str:
        """The words of one reason beside Generate and Post that fit (fits(text) -> bool): the whole line, else its
        first sentence, else a short pointer to the place that holds the whole reason (the Problems tab or the red
        field for a refusal, the tooltip otherwise). Never a line cut inside a word: the reason's home has it whole
        (UI journeys D1, 2026-12-05: "...Generate fi...")."""
        if fits(line):
            return line
        head, sep, rest = line.partition(": ")
        cands = []
        if sep:
            first = rest.split(". ")[0].rstrip(".")
            cands.append("{}: {}.".format(head, first))
            import re as _re
            for m in reversed(list(_re.finditer(r"; |, | \(", first))):   # whole clauses of the first sentence
                cands.append("{}: {}".format(head, first[:m.start()]))
            if "Not posted" in head:
                cands.append(head + (": see the red field" if getattr(self, "_refusal_opened", False) else
                                     ": see Problems"))
            elif head in ("Post is off", self.WILL_REFUSE):        # a click opens the Problems row
                cands.append(head + ": click for Problems")
            cands.append(head + ": point here for why")
        cands.append(head + (":" if sep else ""))
        return next((c for c in cands if fits(c)), cands[-1])

    def refusal_pointer(self, line: str) -> str:
        """A refusal line for the status bar as a whole sentence: a line that ends in a list header ("... Enter in
        the cell data:") loses that header, and the place to fix it is named (UI journeys, consistency)."""
        t = " ".join(str(line).split())
        if t.endswith(":"):
            k = t.rfind(". ")
            t = t[:k + 1] if k > 0 else t[:-1] + "."
        place = "the red field on the Station page" if getattr(self, "_refusal_opened", False) else "the Problems tab"
        return "{} Where to fix it: {}.".format(t, place)

    def make_output_room(self, extra: int) -> int:
        """Give the Output area `extra` px more height, as far as the 3D view keeps its minimum (a problem row
        that must show whole). Returns the px given."""
        out = self.findChild(QDockWidget, "Output")
        if out is None or out.isFloating() or extra <= 0:
            return 0
        spare = self.view_container.height() - self.view_container.minimumHeight()
        add = max(0, min(int(extra), spare))
        if add:
            self.resizeDocks([out], [out.height() + add], Qt.Vertical)
        return add

    def _fit_room(self) -> None:
        """A low window (under SMALL_HEIGHT): the finished progress strip on one line and the Problems list
        without its help, foot and group lines, so a problem row has room under the 3D view's minimum."""
        low = self.isVisible() and self.height() < self.SMALL_HEIGHT     # a window on screen, not a test's
        for p in (getattr(self, "progress_panel", None), getattr(self, "problems_panel", None)):
            if callable(getattr(p, "set_compact", None)):
                p.set_compact(low)
        # the Output dock without its title bar in a low window: its tabs name what it holds
        out = self.findChild(QDockWidget, "Output")
        if out is not None and low != getattr(self, "_out_bare", False):
            self._out_bare = low
            out.setTitleBarWidget(QWidget() if low else None)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        QTimer.singleShot(0, self._fit_why_label)         # after the toolbar has laid out its items again
        self._fit_room()
        # a window started on a large screen and made lower than SMALL_HEIGHT: the right docks share one place
        # before the 3D view shrinks (once; the user may split them again)
        if not getattr(self, "small_layout", True) and e.size().height() < self.SMALL_HEIGHT and \
                not getattr(self, "_right_shared", False):
            self._right_shared = True
            self._share_right_docks()

    # ---------------------------------------------------------------- undo and redo (studio.undo)
    def _undo_note(self) -> None:
        """After an edit: record the programs as they are now (one Undo entry per edit, named in plain words). A
        station that was replaced, or a part or tool library loaded since, starts the lists again."""
        if not hasattr(self, "_undo"):
            return
        from .undo import programs_text
        try:
            text = programs_text(self.station)
        except (TypeError, ValueError):     # a parameter that is not plain data: nothing can be recorded
            return
        if self._undo_reset_due or self._undo_station is not self.station:
            self._undo.reset(text)
            self._undo_station, self._undo_reset_due = self.station, False
        else:
            self._undo.note(text)
        self._undo_refresh()

    def _undo_refresh(self) -> None:
        """The Edit menu entries: named after the edit they undo or redo; off with the reason in words."""
        if not hasattr(self, "act_undo") or not hasattr(self, "_undo"):
            return
        ok, why = self.machine.allowed(SM.Action.UNDO)
        for act, word, has, name in ((self.act_undo, "Undo", self._undo.can_undo(), self._undo.undo_name()),
                                     (self.act_redo, "Redo", self._undo.can_redo(), self._undo.redo_name())):
            if not has:
                text, on = "{}: nothing to {}".format(word, word.lower()), False
            elif not ok:
                text, on = "{} is off: {}".format(word, why), False
            else:
                text, on = "{}: {}".format(word, name), True
            act.setText(text)
            act.setToolTip(text)
            act.setEnabled(on)

    def undo_edit(self, redo: bool = False) -> bool:
        """Undo (Ctrl+Z) or Redo (Ctrl+Y) the last program edit. An undo is an edit: the result on screen is marked
        as changed and never becomes current again (only a new Generate does); the post gate is not touched.
        Refused, with the reason, while Generate, the stock run, the process check or the model evaluation works.
        True when something was undone or redone."""
        word = "Redo" if redo else "Undo"
        ok, why = self.machine.allowed(SM.Action.UNDO)
        if not ok:
            self.say("{} is off: {}".format(word, why))
            self._undo_refresh()
            return False
        self._undo_note()                                   # an edit not recorded yet is recorded first
        got = self._undo.redo() if redo else self._undo.undo()
        if got is None:
            self.statusBar().showMessage("Nothing to {}".format(word.lower()), 4000)
            return False
        text, name = got
        from .undo import programs_of
        # the selection, by position: the steps are new objects after an undo
        cur_p = self.station.programs.index(self._current_program()) \
            if self._current_program() in self.station.programs else 0
        step = self._current_step()
        cur_s = self._current_program().steps.index(step) if step in self._current_program().steps else None
        new = programs_of(text)
        old = self.station.programs
        for i, p in enumerate(new):                         # the same Program objects where they exist: the plan
            if i < len(old):                                # on screen names its program by object
                old[i].name, old[i].steps = p.name, p.steps
                new[i] = old[i]
        self.station.programs = new
        had_result = self._expansion is not None
        self._fire(SM.Event.UNDONE)                         # an edit: the result, stock run and report are changed
        self._posted_key = None
        prog = new[min(cur_p, len(new) - 1)]
        sel = prog.steps[min(cur_s, len(prog.steps) - 1)] if cur_s is not None and prog.steps else None
        self._rebuild_tree(select=sel)
        self.props.show_step(sel)
        self._update_checklist()
        self.station_changed.emit()
        self.say("{}: {}.".format(word, name) + (" The result on screen was made before it: Generate again (F5) "
                                                 "before posting." if had_result else ""))
        self._undo_refresh()
        return True

    def frame_view(self, which: Optional[str] = None) -> None:
        """Frame the 3D view: "iso", "top", "front", "right", or None to fit all in the present direction."""
        self._view(which)

    def frame_cut(self) -> None:
        """Frame the 3D view on the cut: between the stock and the robot, close enough to see the part."""
        self._fit_part_and_robot()

    PART_PAD_M = 0.05       # around the stone and the tool tip (Fit part)

    def shown_q(self):
        """The joint values the 3D view shows: the simulation sample under the bar, else the robot panel's pose."""
        if len(self.sim_q):
            return self.sim_q[int(min(max(self.sim.value(), 0), len(self.sim_q) - 1))]
        return self.robot_panel.q

    def part_box(self, q=None):
        """The box (lo, hi; m, robot base frame) Fit part frames: the stock (else the part, else the work frame
        origin) and the tool tip at `q` (default the pose shown), padded by PART_PAD_M."""
        q = self.shown_q() if q is None else q
        w, diag = self._work_centre()
        pts = [w - diag / 2, w + diag / 2] if diag > 0 else [w]
        pts.append(np.asarray(self.robot.tcp(q), dtype=float)[:3, 3])
        P = np.array(pts, dtype=float)
        return P.min(0) - self.PART_PAD_M, P.max(0) + self.PART_PAD_M

    def frame_part(self) -> None:
        """Fit part: the stone and the tool tip fill the 3D view, seen from the present direction."""
        lo, hi = self.part_box()
        win = self.view.win
        win.frame_box(lo, hi, min_dist=0.2)
        win.update_camera()

    def select_step(self, step, seek: bool = False) -> bool:
        """Select a program step in the work tree: a program.Step, or its 0-based index in the generated
        program. With seek, the simulation bar goes to the step's first point. False when there is no such step."""
        prog = self._expanded_prog or self._current_program()
        if isinstance(step, int):
            if not 0 <= step < len(prog.steps):
                return False
            step = prog.steps[step]
        from PySide6.QtWidgets import QTreeWidgetItemIterator
        it = QTreeWidgetItemIterator(self.tree)
        while it.value() is not None:
            if it.value().data(0, ROLE) is step:
                self.tree.setCurrentItem(it.value())
                if seek and self._expansion is not None and step in prog.steps:
                    k = prog.steps.index(step)
                    n = 0
                    for seg in self._expansion.segments:
                        if getattr(seg, "step", None) == k:
                            self.sim.setValue(n)
                            break
                        n += len(seg.q)
                return True
            it += 1
        return False

    def current_program(self) -> program.Program:
        """The program the work tree's selection is in (the first program when none is)."""
        return self._current_program()

    def current_step(self):
        """The selected program.Step, or None."""
        return self._current_step()

    def add_dock(self, title: str, widget, area=Qt.RightDockWidgetArea, scroll: bool = False) -> QDockWidget:
        """A dock with `widget`; `title` is also its object name (unique per dock)."""
        return self._dock(title, widget, area, scroll)

    def add_tab(self, widget, title: str, where: str = "bottom") -> int:
        """A tab in the Output dock under the 3D view (where="bottom") or in the Objects dock (where="objects").
        Returns its index."""
        return (self.objects_tabs if where == "objects" else self.bottom_tabs).addTab(widget, title)

    def say(self, text):
        self.log.appendPlainText(text)
        self.statusBar().showMessage(text.splitlines()[0][:200], 8000)

    # ---------------------------------------------------------------- robot and tools
    def _set_robot(self, name, first=False):
        if not first and name != self.station.robot:
            # a plan of another robot cannot be shown or played with this one: it goes, a Generate is cancelled
            self._fire(SM.Event.ROBOT_CHANGED)
        self.station.robot = name
        self.robot = program.load_robot(name)
        self.say("Loading {} visual meshes ...".format(program.ROBOTS[name][0]))
        QApplication.processEvents()
        self.view.set_robot(self.robot, link_meshes(self.robot))
        self.ur_credit.setVisible(ur_meshes.shown(name))
        self._fill_dialects()
        self.robot_panel.combo.blockSignals(True)
        self.robot_panel.combo.setCurrentIndex(self.robot_panel.combo.findData(name))
        self.robot_panel.combo.blockSignals(False)
        self.robot_panel.set_robot(self.robot, program.HOME.get(name, [0.0] * self.robot.dof))
        if (name.startswith("kr") or name == "irb6700") and first is False:
            self.station.work_xyz = [1.6, 0.0, 0.3]
        elif name in ("ur10e", "ur20", "ur30") and first is False:
            self.station.work_xyz = [0.7, 0.0, 0.0]
        if not first:
            self.station.spindle = None   # the new cell's default spindle
        key = spindles.DEFAULT_FOR_ROBOT.get(name)
        self.robot_panel.spindle.blockSignals(True)
        self.robot_panel.spindle.setCurrentIndex(max(0, self.robot_panel.spindle.findData(key)))
        self.robot_panel.spindle.blockSignals(False)
        self._mount(self._first_tool())
        self._refresh_scene()
        self._rebuild_tree()

    def _robot_moved(self, q):
        self.view.update_robot(self.robot.link_transforms(q), self.robot.tcp(q))
        if self.view.win.gizmo_on and not self.view.win._dragging:
            self.view.set_gizmo(self.robot.tcp(q), self._gizmo_axes())
        self._jog_changed()

    # ---------------------------------------------------------------- collision-checked jogging (N1)
    def _jog_changed(self):
        """A jogged pose: a new sequence number; the check goes out when the throttle timer fires."""
        if not hasattr(self, "_jog_timer"):
            return
        self._jog_seq += 1
        if not self.robot_panel.jog_check.isChecked():
            self.view.set_robot_alert(False)
            self.robot_panel.contact.setText("")
            return
        if not self._jog_timer.isActive():
            self._jog_timer.start()

    def _jog_send(self):
        """Send the latest pose to the worker unless a check is running (its result sends the latest again)."""
        if self._jog_inflight or not self.robot_panel.jog_check.isChecked():
            return
        import copy
        import hashlib
        key = hashlib.sha1(self.station.to_json().encode("utf-8")).hexdigest()
        st = copy.deepcopy(self.station) if key != self._jog_key else None
        self._jog_key = key
        self._jog_inflight = True
        self._jog_sent = self._jog_seq
        self.jog_request.emit((self._jog_seq, key, st, np.asarray(self.robot_panel.q, dtype=float).copy(),
                               float(getattr(self, "_yaw", 0.0)), bool(self._wire_mounted)))

    def _jog_result(self, seq, hit, text):
        self._jog_inflight = False
        J = SM.Jog
        if hit is None:
            self._fire(SM.Event.JOG_FAILED if "failed" in text else SM.Event.JOG_UNAVAILABLE, quiet=True)
        elif not self.machine.is_in(J, J.READY):
            self._fire(SM.Event.JOG_ANSWERED, quiet=True)
        self._say_ready()
        if hit is None:
            self._jog_key = None if "failed" in text else self._jog_key
            self.view.set_robot_alert(False)
            self.robot_panel.contact.setText(text)
        elif seq == self._jog_seq:                       # the pose shown is the one checked
            self.view.set_robot_alert(hit)
            self.robot_panel.contact.setText("<span style='color:" + theme.c("alert") + "'><b>Contact</b>: the robot touches the "
                                             "cell, the table or the part</span>" if hit else "No contact")
        if seq != self._jog_seq and self.robot_panel.jog_check.isChecked():
            self._jog_send()                             # the robot moved on while checking: check the latest

    def _jog_cell(self, what):
        """The jog check builds the collision cell of a new station in its thread (seconds): the panel says so. The
        first one is part of start-up. No summary stays: the Robot panel shows the check's result."""
        if what == "start":
            first, self._cell_seen = not getattr(self, "_cell_seen", False), True
            self._fire(SM.Event.JOG_LOADING, quiet=True)
            self._cell_progress = self.progress_panel.begin(
                "Starting: the jog collision check" if first else "Jog collision check", keep_summary=first)
            self._cell_progress.handle(PE.ProgressEvent("stage", stage="cell"))
            if first and not self._ready_said:
                self._start_op = self._cell_progress     # ends with the Ready line (window._say_ready)
        else:
            if self.machine.is_in(SM.Jog, SM.Jog.LOADING):
                self._fire(SM.Event.JOG_LOADED, quiet=True)
            if getattr(self, "_start_op", None) is not self._cell_progress or self._cell_progress is None:
                self.progress_panel.end(self._cell_progress)
            self._cell_progress = None

    def _set_spindle(self, key):
        self.station.spindle = spindles.to_dict(spindles.PRESETS[key])
        self._mount(self._first_tool())
        self._rebuild_tree()

    def _first_tool(self):
        tools = self._tools()
        for p in self.station.programs:
            for s in p.steps:
                if s.params.get("tool") in tools:
                    return tools[s.params["tool"]]
        return None

    def _mount(self, tool):
        """Show the spindle with `tool` in its collet and make the cutter tip the robot's TCP (wire tools: the
        station's wire_saw end effector when stated, else the bow from the cell URDF, flange TCP)."""
        wire = tool is not None and tool.kind in (lc.ToolKind.DiamondWire, lc.ToolKind.MultiWireSaw)
        self._wire_mounted = wire
        wire_ee = program._wire_ee(self.station) if wire else None
        self.view.show_wire_tool(wire and wire_ee is None)
        if wire:
            self.robot.tcp_offset = np.eye(4)
            if wire_ee is not None:
                self.view.set_end_effector(wire_ee, float(getattr(tool, "diameter", 0.0) or 0.0))
            else:
                self.view.set_tool(None, [], np.eye(4))
        else:
            sp = self.station.spindle_model()
            so = spindles.stickout(tool) if tool is not None else 0.0
            self.robot.tcp_offset = self.station.tool_tcp(tool) if tool is not None else sp.tcp(0.0)
            self.view.set_tool(sp, spindles.cutter_parts(tool, so) if tool is not None else [],
                               self.robot.tcp_offset)
        self._robot_moved(self.robot_panel.q)
        self.robot_panel.set_q(self.robot_panel.q, emit=False)

    def _load_builtin_tools(self):
        self.tool_lib = list(lc.stone_tool_library().tools) + list(lc.wood_tool_library().tools)
        self._tools_changed()

    def _tools_changed(self):
        self.tools_panel.set_tools(self.tool_lib)
        self.props.tools = self.tool_lib
        self._rebuild_tree()

    def _tools(self) -> Dict[str, object]:
        return {t.id: t for t in self.tool_lib}

    def _load_tools(self):
        fn, _ = QFileDialog.getOpenFileName(self, "Tool library", "", "CSV (*.csv)")
        if fn:
            try:
                self.tool_lib = list(lc.read_tool_library(fn).tools)
                self.station.tool_library = fn
                self._fire(SM.Event.TOOLS_REPLACED)      # a result made with the old tools is outdated
                self._tools_changed()
                self.say("Loaded {} tools from {}".format(len(self.tool_lib), fn))
            except Exception as e:   # noqa: BLE001
                QMessageBox.warning(self, "Tool library", str(e))

    def _save_tools(self):
        fn, _ = QFileDialog.getSaveFileName(self, "Save tool library", "tools.csv", "CSV (*.csv)")
        if fn:
            lib = lc.ToolLibrary()
            lib.tools = self.tool_lib
            ok = lc.write_tool_library(lib, fn)
            self.say("Saved tool library to {}".format(fn) if ok else "Could not write {}".format(fn))

    def _assign_tool(self, tid):
        step = self._current_step()
        if step is None:
            self.say("Select a step first, then pick its tool")
            return
        fam = step.spec.tool_family
        tool = self._tools()[tid]
        if fam and fam != "any" and fam not in lc.tool_operations(tool.kind):
            self.say("{} does not fit {} (needs a '{}' tool)".format(tid, step.spec.label, fam))
            return
        step.params["tool"] = tid
        self._rebuild_tree(select=step)

    # ---------------------------------------------------------------- tree
    def _rebuild_tree(self, select=None):
        self.tree.blockSignals(True)
        self.tree.clear()
        st = self.station
        self.props.targets = st.targets
        root = QTreeWidgetItem(["Station"])
        root.setIcon(0, glyph_icon("St", theme.c("badge_tools"), 20))
        self.tree.addTopLevelItem(root)
        rob = QTreeWidgetItem(root, ["{} (base)".format(program.ROBOTS[st.robot][0])])
        rob.setIcon(0, glyph_icon("R", theme.c("cat_robot"), 20))
        used = sorted({s.params.get("tool") for p in st.programs for s in p.steps if s.params.get("tool")})
        sp = st.spindle_model()
        spi = QTreeWidgetItem(rob, ["Spindle: {} ({}, gauge {:.0f} mm{})".format(
            sp.name, sp.collet, sp.gauge(), "" if sp.source != "example" else ", example size")])
        spi.setIcon(0, glyph_icon("Sp", theme.c("badge_spindle"), 20))
        wee = program._wire_ee(st)
        if wee is not None:
            a_mm, b_mm = wee.wire_line()
            eei = QTreeWidgetItem(rob, ["Wire bow: {} (span {:.0f} mm)".format(
                wee.data.get("name", wee.id), float(np.linalg.norm(b_mm - a_mm)))])
            eei.setIcon(0, glyph_icon("WB", theme.c("badge_spindle"), 20))
        tools = QTreeWidgetItem(spi, ["Tools ({} in library)".format(len(self.tool_lib))])
        tools.setIcon(0, glyph_icon("T", theme.c("badge_tools"), 20))
        for tid in used:
            t = self._tools().get(tid)
            QTreeWidgetItem(tools, ["{}  {}".format(tid, t.name if t else "(missing)")])
        work = QTreeWidgetItem(root, ["Work frame  {:.3f}, {:.3f}, {:.3f} m".format(*st.work_xyz)])
        work.setIcon(0, glyph_icon("F", theme.c("cat_setup"), 20))
        part = QTreeWidgetItem(work, ["Part: " + (Path(st.part_path).name if st.part_path else
                                                  ("demo dome" if self.part_tris is not None else "none"))])
        part.setIcon(0, glyph_icon("P", theme.c("badge_part"), 20))
        if st.stock:
            s = st.stock
            stock = QTreeWidgetItem(work, ["Stock {:.0f} x {:.0f} x {:.0f} mm".format(
                s["xmax"] - s["xmin"], s["ymax"] - s["ymin"], s["zmax"] - s["zmin"])])
            stock.setIcon(0, glyph_icon("B", theme.c("badge_stock"), 20))
        tgs = QTreeWidgetItem(root, ["Targets ({})".format(len(st.targets))])
        tgs.setIcon(0, glyph_icon("+", theme.c("badge_tcp"), 20))
        tgs.setToolTip(0, "Saved robot positions. Ctrl+T saves the current one; double-click moves the robot there")
        for t in st.targets:
            ti = QTreeWidgetItem(tgs, ["{}   {:.1f}, {:.1f}, {:.1f} mm".format(
                t["name"], *(np.asarray(t["pose"])[:3, 3] * 1000))])
            ti.setData(0, ROLE + 1, "target")
            ti.setData(0, ROLE + 2, t["name"])
            ti.setIcon(0, glyph_icon("T", theme.c("badge_tcp"), 20))
        tgs.setExpanded(True)
        progs = QTreeWidgetItem(root, ["Programs"])
        progs.setIcon(0, glyph_icon("Pg", theme.c("cat_robot"), 20))
        sel_item = None
        for p in st.programs:
            pi = QTreeWidgetItem(progs, [p.name])
            pi.setData(0, ROLE + 1, "program")
            pi.setData(0, ROLE + 2, p)
            pi.setIcon(0, glyph_icon("()", theme.c("cat_robot"), 20))
            for s in p.steps:
                si = QTreeWidgetItem(pi, [s.title()])
                si.setData(0, ROLE, s)
                si.setIcon(0, step_icon(s.spec))
                why = self._feed_missing(s)
                sf = self.step_feeds.get(id(s))
                if why:                                            # visible before Generate
                    theme.tint(si, "list_check", 0)
                    si.setText(0, s.title() + "   (no feed)")
                    si.setToolTip(0, why)
                elif sf is not None:                               # the stock run exists: the feed against its limit
                    over = sf.limit.feed is not None and sf.programmed > sf.limit.feed
                    si.setText(0, "{}   [{}]".format(s.title(), sf.badge()))
                    theme.tint(si, "list_check" if over else "list_ready" if sf.limit.feed else "list_none", 0)
                    si.setToolTip(0, sf.tooltip())
                si.setData(0, ROLE + 3, si.text(0))                 # the text without the result's notes
                note = self._step_note(p, s)
                if note:
                    si.setText(0, si.text(0) + "   " + note)
                if s is select:
                    sel_item = si
            pi.setExpanded(True)
        for it in (root, rob, work, progs):
            it.setExpanded(True)
        self.tree.blockSignals(False)
        self._update_checklist()
        if sel_item is not None:
            self.tree.setCurrentItem(sel_item)
        self._undo_note()                # every tree edit passes here: add, delete, move, duplicate, tool choice

    def _step_note(self, prog, step) -> str:
        """The state of a step for its row in the work tree, from the result on screen: its time, and a mark and
        a word when it is not Ready (Running, Blocked, Check). "" when there is nothing to say."""
        if step not in prog.steps:
            return ""
        k = prog.steps.index(step)
        m, f, gp = self.machine, self._gen_flight, self._gen_progress
        if f is not None and f["prog"] is prog and m.is_in(SM.Generate, SM.Generate.RUNNING) and \
                getattr(gp, "step", None) == k:
            return "\u25b8 Running"
        ex = self._expansion
        if ex is None or prog is not self._expanded_prog:
            return ""
        if m.is_in(SM.Result, SM.Result.STALE, SM.Result.OUTDATED):
            return "! Check: changed since Generate"
        if not m.is_in(SM.Result, SM.Result.FRESH, SM.Result.BLOCKED):
            return ""
        from .progress_ui import fmt_duration
        secs = sum(float(o.get("seconds") or 0.0) for o in getattr(ex, "ops", []) or []
                   if isinstance(o, dict) and o.get("step") == k)
        bits = [fmt_duration(secs)] if secs > 0 else []
        sev = {getattr(i, "severity", "") for i in getattr(ex, "issues", []) or [] if getattr(i, "step", None) == k}
        if "error" in sev:
            bits.append("\u2718 Blocked")
        elif "warning" in sev:
            bits.append("! Check")
        return "   ".join(bits)

    def _refresh_step_notes(self):
        """Bring the notes of the step rows up to the result on screen, in place (the selection stays)."""
        if not hasattr(self, "tree"):
            return
        from PySide6.QtWidgets import QTreeWidgetItemIterator
        it = QTreeWidgetItemIterator(self.tree)
        while it.value() is not None:
            item = it.value()
            s, base = item.data(0, ROLE), item.data(0, ROLE + 3)
            if isinstance(s, program.Step) and base and item.parent() is not None:
                note = self._step_note(item.parent().data(0, ROLE + 2), s)
                text = base + ("   " + note if note else "")
                if item.text(0) != text:
                    item.setText(0, text)
            it += 1

    def _sync_programs(self):
        """Program step order from the tree (after a drag)."""
        progs = []
        for i in range(self.tree.topLevelItemCount()):
            root = self.tree.topLevelItem(i)
            for j in range(root.childCount()):
                if root.child(j).text(0) == "Programs":
                    pr = root.child(j)
                    for k in range(pr.childCount()):
                        pi = pr.child(k)
                        p = pi.data(0, ROLE + 2)
                        p.steps = [pi.child(m).data(0, ROLE) for m in range(pi.childCount())]
                        progs.append(p)
        if progs:
            self.station.programs = progs
        self._rebuild_tree()

    def _current_program(self) -> program.Program:
        it = self.tree.currentItem()
        while it is not None:
            if it.data(0, ROLE + 1) == "program":
                return it.data(0, ROLE + 2)
            it = it.parent()
        return self.station.programs[0]

    def _current_step(self) -> Optional[program.Step]:
        it = self.tree.currentItem()
        return it.data(0, ROLE) if it is not None and isinstance(it.data(0, ROLE), program.Step) else None

    def _new_step(self, sid) -> program.Step:
        spec = catalog.BY_ID[sid]
        params = catalog.default_params(spec)
        step = program.Step(sid, params)
        cur = self._current_step()
        tool_now = None
        for p in self.station.programs:
            for s in p.steps:
                if s.params.get("tool"):
                    tool_now = s.params["tool"]
        if spec.tool_family and spec.tool_family != "any":
            fits = [t.id for t in self.tool_lib if spec.tool_family in lc.tool_operations(t.kind) and
                    (lc.has_cutter(t) or sid not in cam.GENERATORS or
                                                                          sid in catalog.NO_CUTTER_MODEL)]
            if tool_now in fits:
                step.params["tool"] = tool_now
            elif fits:
                step.params["tool"] = fits[0]
        if sid == "movej":
            step.params["joints"] = [math.degrees(v) for v in self.robot_panel.q]
        if sid == "movel":
            step.params["pose"] = self.robot.tcp(self.robot_panel.q).tolist()
        del cur
        return step

    def _add_step(self, sid):
        prog = self._current_program()
        step = self._new_step(sid)
        cur = self._current_step()
        if sid == "setup":
            self._do_setup(step)
        if cur is not None and cur in prog.steps:
            prog.steps.insert(prog.steps.index(cur) + 1, step)
        else:
            prog.steps.append(step)
        self._rebuild_tree(select=step)
        self.say("Added {}".format(step.title()))

    def _add_step_at(self, sid, target_item):
        if target_item.data(0, ROLE + 1) == "program":
            prog = target_item.data(0, ROLE + 2)
            idx = len(prog.steps)
        else:
            prog = target_item.parent().data(0, ROLE + 2)
            idx = prog.steps.index(target_item.data(0, ROLE)) + 1
        step = self._new_step(sid)
        if sid == "setup":
            self._do_setup(step)
        prog.steps.insert(idx, step)
        self._rebuild_tree(select=step)

    def _tree_menu(self, pos):
        it = self.tree.itemAt(pos)
        m = QMenu(self)
        step = it.data(0, ROLE) if it is not None else None
        if it is not None and it.data(0, ROLE + 1) == "target":
            name = it.data(0, ROLE + 2)
            m.addAction("Move robot here", lambda: self._goto_target(name))
            m.addAction("Add joint move to it", lambda: self._target_step("movej", name))
            m.addAction("Add linear move to it", lambda: self._target_step("movel", name))
            m.addAction("Update from current position", lambda: self._save_target(name))
            m.addAction("Rename", lambda: self._rename_target(name))
            m.addAction("Delete target", lambda: self._delete_target(name))
            m.exec(self.tree.viewport().mapToGlobal(pos))
            return
        if isinstance(step, program.Step):
            m.addAction("Delete step", lambda: self._delete_step(step))
            m.addAction("Duplicate step", lambda: self._dup_step(step))
        if it is not None and it.data(0, ROLE + 1) == "program":
            p = it.data(0, ROLE + 2)
            m.addAction(self.NEXT_GENERATE.replace("program", "this program"), lambda: self._simulate(prog=p))
            m.addAction("Post this program", lambda: self._post(prog=p))
            m.addAction("Delete program", lambda: self._delete_program(p))
        m.addAction("Add program", self._add_program)
        m.exec(self.tree.viewport().mapToGlobal(pos))

    def _delete_step(self, step):
        if self.ask_before_discard and not self._confirm(
                "Delete step", "Delete the step '{}'? Undo (Ctrl+Z) brings it back.".format(step.title())):
            return
        for p in self.station.programs:
            if step in p.steps:
                p.steps.remove(step)
        self._rebuild_tree()

    def _dup_step(self, step):
        for p in self.station.programs:
            if step in p.steps:
                s2 = program.Step(step.kind, dict(step.params), step.label)
                p.steps.insert(p.steps.index(step) + 1, s2)
                self._rebuild_tree(select=s2)
                return

    def _add_program(self):
        self.station.programs.append(program.Program("Prog{}".format(len(self.station.programs) + 1)))
        self._rebuild_tree()

    def _delete_program(self, p):
        if len(self.station.programs) <= 1:
            self.say("The last program is not deleted: a station has at least one program.")
            return
        if self.ask_before_discard and not self._confirm(
                "Delete program", "Delete the program '{}' with its {} steps? Undo (Ctrl+Z) brings it back.".format(
                    p.name, len(p.steps))):
            return
        self.station.programs.remove(p)
        if (getattr(self, "_gen_failed", None) or {}).get("prog") is p:
            self._gen_failed = None              # its rows go; the Problems tab lists the result on screen whole
        self._rebuild_tree()
        from . import problems_ui
        problems_ui.refresh(self)

    def _selected(self):
        self.selection_changed.emit()
        it = self.tree.currentItem()
        if it is not None and it.parent() is None:                  # the Station root
            self.props.show_station(self.station, self._station_edited, self)
            return
        self.props.show_step(self._current_step())

    CHECKLIST = (("cell", "1  Cell: robot, spindle, table"), ("part", "2  Part loaded"),
                 ("frame", "3  Work frame within reach"), ("stock", "4  Stock defined"),
                 ("feeds", "5  Material and feeds"), ("ops", "6  Operations added"),
                 ("gen", "7  Generate program (F5)"), ("check", "8  Reach and collisions checked"),
                 ("post", "9  Posted (Ctrl+P)"))

    def _update_checklist(self):
        """The nine "Part to program" steps: their conditions are computed here (the source of truth), kept as
        rows (window.checklist_rows()), passed through a panel's hook when one is set, and shown in the list."""
        if not hasattr(self, "checklist"):
            return
        self._sync_states()
        st = self.station
        steps = [s for p in st.programs for s in p.steps]
        cutting = [s for s in steps if s.kind in cam.GENERATORS or s.kind in self.GENERATING]
        ex = self.expansion
        m = self.machine
        # current: made from exactly what is on screen (the machine's Result region; the key is compared in
        # _sync_states)
        fresh = ex is not None and m.is_in(SM.Result, SM.Result.FRESH, SM.Result.BLOCKED)
        frame_ok = None
        if st.stock is not None:
            s = st.stock
            T = program.down_pose(st.work_frame(), [(s["xmin"] + s["xmax"]) / 2, (s["ymin"] + s["ymax"]) / 2,
                                                    s["zmax"] + 20.0])
            _, frame_ok = program.solve_start(self.robot, T, self.robot_panel.q, tries=4)
        state = {"cell": True, "part": self.part is not None or bool(st.ruled_path),
                 "frame": frame_ok, "stock": st.stock is not None,
                 "feeds": (not any(self._feed_missing(s) for s in steps)) if cutting else None,
                 "ops": bool(cutting), "gen": fresh,
                 "check": (fresh and not ex.errors and ex.unreachable == 0) if fresh else None,
                 # a result with errors is never "Posted": Post refuses it
                 "post": m.is_in(SM.Result, SM.Result.FRESH) and ex is not None and self._posted_key == ex.key}
        tips = {"frame": "Select the Station item and move the work frame; the stock top centre must be reachable",
                "feeds": "A step marked 'no feed' needs a feed (or a material with cutting data)",
                "check": "See the Problems tab", "part": "Part button on the toolbar, or open an example",
                "ops": "Machining toolbar or the Operations palette",
                "gen": "{} after every change".format(self.NEXT_GENERATE),
                "post": "Post (Ctrl+P) writes the controller program"}
        if not fresh:                                 # the reason in the machine's words
            tips["gen"] = SM.WORDS[m.state(SM.Result)][2] or tips["gen"]
        if not state["post"]:
            tips["post"] = m.allowed(SM.Action.POST)[1] or tips["post"]
        # rows 8 and 9 show what the post gate would do (window.post_gate reads its conditions, changes none):
        # Ready = Post goes through, Check = Post asks for a recorded Yes, Blocked = Post refuses
        gate = self.post_gate() if fresh else None
        rows = []
        for key, text in self.CHECKLIST:
            v = state[key]
            amber = v is False and key in ("frame", "feeds", "check")
            row = {"key": key, "text": text, "state": v,
                   "mark": "ready" if v else ("check" if amber else "none"),
                   "word": "Ready" if v else ("Check" if amber else "To do"),
                   "reason": "" if v else tips.get(key, ""), "tip": tips.get(key, ""),
                   "jump": (lambda k=key: self._checklist_jump(k))}
            if gate is not None and key == "check":
                errs = m.is_in(SM.Result, SM.Result.BLOCKED)
                asks = [a for a in gate["asks"] if "out of reach" in a or "collision check" in a]
                row.update(gate="blocked" if errs else "check" if asks else "ready")
                if errs:
                    row.update(mark="blocked", word="Blocked", reason="The result has errors: Post refuses. " +
                               tips["check"] + ".")
                elif asks:
                    row.update(mark="check", word="Check", reason="Post will ask: " + "; ".join(asks) + ".")
            if gate is not None and key == "post":
                row.update(gate=gate["state"])
            if gate is not None and key == "post" and not v:
                row.update(mark=gate["state"] if gate["state"] != "ready" else "none",
                           word={"ready": "Ready", "check": "Check", "blocked": "Blocked"}[gate["state"]],
                           reason=gate["why"] or "Post (Ctrl+P) writes the controller program.")
            rows.append(row)
        self._checklist_rows = rows
        if self._checklist_hook is not None:
            try:
                rows = list(self._checklist_hook([dict(r) for r in rows]))
            except Exception as e:   # noqa: BLE001 - a panel's hook never breaks the list
                self.say("Checklist hook failed: {}: {}".format(type(e).__name__, e))
        self._checklist_shown = rows
        self.checklist.clear()
        for k, r in enumerate(rows):
            # the mark of the row (as the strip shows it), and its word whenever it is not Ready: never colour alone
            mark = r.get("mark") or ("ready" if r.get("state") else "none")
            glyph = {"ready": "\u2714", "check": "!", "blocked": "\u2718"}.get(mark, "\u00b7")
            word = "" if mark == "ready" else (r.get("word") or {"check": "Check", "blocked": "Blocked"}.get(
                mark, "To do"))
            it = QListWidgetItem("{}  {}{}".format(glyph, word + ":  " if word else "", r.get("text", "")))
            if mark != "blocked":                 # Blocked: the normal text colour with the cross (design C.1)
                theme.tint(it, {"ready": "list_ready", "check": "list_check"}.get(mark, "list_quiet"))
            it.setData(ROLE, r.get("key"))
            it.setData(ROLE + 1, k)
            it.setToolTip(str(r.get("reason") or r.get("tip") or ""))
            it.setData(Qt.AccessibleTextRole, "{}: {}".format(r.get("word", ""), r.get("text", "")))
            self.checklist.addItem(it)
        self.checklist_changed.emit()

    def _checklist_go(self, it):
        rows = getattr(self, "_checklist_shown", [])
        k = it.data(ROLE + 1)
        jump = rows[k].get("jump") if isinstance(k, int) and 0 <= k < len(rows) else None
        if callable(jump):
            jump()
        else:
            self._checklist_jump(it.data(ROLE))

    def _checklist_jump(self, key):
        """Take the user to where a checklist step is done."""
        if key == "part":
            self._load_part()
        elif key in ("frame", "stock", "feeds"):
            self.tree.setCurrentItem(self.tree.topLevelItem(0))
            self._raise_dock("Properties")
            # the Station page with the focus on the field of the step (the stock is set by a Setup step)
            self.props.focus_field(label={"frame": "Work frame x", "feeds": "Material"}.get(key, "Work frame x"))
        elif key == "cell":
            self._raise_dock("Robot panel")
            self.robot_panel.combo.setFocus(Qt.OtherFocusReason)
        elif key == "ops":
            ops = getattr(self, "operations_panel", None) or self.palette
            self.show_tab(ops)
            if getattr(ops, "search", None) is not None:
                ops.search.setFocus(Qt.OtherFocusReason)
        elif key == "gen":
            self._simulate()
        elif key in ("check",):
            self.show_problems()
        elif key == "post":
            self._post()

    def _raise_dock(self, name: str) -> None:
        d = self.findChild(QDockWidget, name)
        if d is not None:
            d.show()
            d.raise_()

    def _model_issues_changed(self):
        """The model side changed (a cleared ruled-face file, a selection that stopped or started resolving): show
        the Issues list again with the last expansion's rows."""
        if hasattr(self, "issues") and hasattr(self, "bottom_tabs"):       # not while the window is being built
            self._show_issues(getattr(self, "_issues_ex", None))

    def _show_issues(self, ex):
        self._issues_ex = ex
        self.issues.clear()
        # the model's own rows first: a ruled-face file cleared by the model stack, selections that do not resolve
        rows = self.issues_rows()
        colours = {"error": "list_error", "warning": "list_check", "check": "list_check"}
        for sev, text, step in rows:
            it = QListWidgetItem(text)
            theme.tint(it, colours.get(sev, "list_quiet"))
            it.setData(ROLE, step)
            self.issues.addItem(it)
        if not self.issues.count():
            self.issues.addItem(QListWidgetItem("No issues"))
        i = self.bottom_tabs.indexOf(self._tab_now(self.issues))
        if i >= 0 and self._tab_now(self.issues) is self.issues:
            self.bottom_tabs.setTabText(i, "Issues ({})".format(len(rows)))
        self.issues_changed.emit()
        if any(sev == "error" for sev, _, _ in rows) or (ex is not None and ex.unreachable):
            self.show_tab(self.issues)

    def _feed_missing(self, s) -> str:
        """Why a cutting step would be refused at post time for lack of a feed ('' when a feed exists)."""
        if s.kind not in cam.GENERATORS and s.kind not in ("disc_cut", "disc_comb", "disc_ruled"):
            return ""
        if s.kind == "tap":
            return ""                                  # the tap feed is pitch x rpm, set in the move
        if float(s.params.get("feed") or 0) > 0:
            return ""
        t = self._tools().get(str(s.params.get("tool") or ""))
        if t is None:
            return "no tool"
        if float(getattr(t, "feed", 0) or 0) > 0:
            return ""
        try:
            from .. import cutting_data
            sp = self.station.spindle_model()
            if cutting_data.suggest(t, self.station.material, float(s.params.get("stepdown", 0) or 0), sp.max_rpm,
                                    self.station.robot_factor).feed > 0:
                return ""
        except Exception:   # noqa: BLE001
            pass
        return ("No feed: the step, tool {} and the cutting data for {} give none. Set the step's feed; "
                "posting is refused until then.".format(t.id, self.station.material))

    def _table_mode_changed(self, mode):
        """The table is driven differently: the planning model (the collision backend with or without a table joint)
        is built again on the next simulation, so the present expansion is stale."""
        self.say("Table driven by '{}': simulate again; the collision backend is rebuilt from the station".format(mode))
        self._posted_key = None
        self._fire(SM.Event.TABLE_MODE_CHANGED)      # the stock run and the report go; the key marks the result
        self._update_checklist()
        self._cell_page_refresh()

    def _cell_page_refresh(self):
        """The Cell setup page reads the station again (a change made elsewhere: the table mode, the controller
        generation, an imported controller profile), so its rows are the checklist's (one source of truth)."""
        page = getattr(self, "cell_page", None)
        if page is not None:
            page.set_station(self.station, self)

    def _station_edited(self):
        self._refresh_scene()
        self._update_checklist()
        self.station_changed.emit()

    def _cell_changed(self):
        """A value of the Cell setup page changed the station: the same as an edit on the Station page."""
        if self.props.step is None and getattr(self.props, "_shown", (None,))[0] == "station":
            self.props.show_station(self.station, self._station_edited, self)
        self._station_edited()

    def _cell_teach_source(self) -> Optional[dict]:
        """The pose the Cell setup page takes (Set from current pose): the robot shown, as jogged or dragged with
        the TCP handle in 3D."""
        if getattr(self, "robot", None) is None:
            return None
        q = np.asarray(self.robot_panel.q, float)
        from .posture import classify_code
        try:
            code = int(classify_code(self.robot, q[None])[0])
        except Exception:   # noqa: BLE001 - a robot without a closed-form configuration rule: no code
            code = None
        # where the pose shown comes from (audit 2026-12-06 round 2): "jogged" (the robot panel or the TCP handle),
        # "simulation frame" (the simulation bar, a replayed result included) or "startup pose"; and whether the jog
        # check found it colliding. The page refuses to teach from any but a jogged pose clear of the cell
        origin = getattr(self, "_pose_origin", "startup pose")
        ex = getattr(self, "_expansion", None)
        if origin == "simulation frame" and ex is not None and getattr(ex, "origin", ""):
            origin = "simulation frame ({})".format(ex.origin)
        return {"joints_deg": [math.degrees(v) for v in q], "tcp": self.robot.tcp(q), "code": code,
                "origin": origin, "colliding": bool(getattr(self.view, "_alert", False))}

    def show_cell_item(self, key: str):
        """Open the Cell setup page at a checklist item (or a Station place name of a cell field); the field."""
        page = getattr(self, "cell_page", None)
        if page is None:
            return None
        self.objects_tabs.setCurrentWidget(page)
        for d in self.findChildren(QDockWidget):
            if d.widget() is not None and d.widget().isAncestorOf(page):
                d.show()
                d.raise_()
        return page.focus_item(key)

    def _objects_tab(self, *_):
        """The Model tab shows its chosen row in Properties; leaving the Select tab ends picking."""
        w = self.objects_tabs.currentWidget()
        if w is self.modeller.panel:
            item = self.modeller.panel.current_item()
            if item is not None:
                self.props.show_step(item)
        elif w is not self.modeller.select:
            self.modeller.set_pick_mode(False)

    def _step_edited(self):
        from .model_ui import ModelItem
        if isinstance(self.props.step, ModelItem):      # a row of the model stack: evaluate it again (a worker)
            self.modeller.item_edited()
            return
        it = self.tree.currentItem()
        step = self._current_step()
        if it is not None and step is not None:
            it.setText(0, step.title())
            it.setData(0, ROLE + 3, step.title())
        self._update_checklist()         # an edited step: the result is no longer current (_sync_states)
        self._undo_note()                # one Undo entry; a spin-box drag folds into one (studio.undo.FOLD_S)

    # ---------------------------------------------------------------- targets and the TCP handle
    def _save_target(self, name=""):
        tool = self._first_tool()
        t = self.station.add_target(self.robot_panel.q, self.robot.tcp(self.robot_panel.q),
                                    getattr(tool, "id", "") if tool is not None else "", name)
        self.props.targets = self.station.targets
        self._rebuild_tree()
        self.say("Saved target {} at {:.1f}, {:.1f}, {:.1f} mm".format(t["name"], *(np.asarray(t["pose"])[:3, 3] *
                                                                                    1000)))
        return t

    def _goto_target(self, name):
        t = self.station.target(name)
        if t is not None:
            self.robot_panel.set_q(np.radians(np.asarray(t["joints"], dtype=float)))
            self.say("Robot at target {}".format(name))

    def _target_step(self, kind, name):
        step = program.Step(kind, dict(catalog.default_params(catalog.BY_ID[kind]), target=name))
        prog = self._current_program()
        cur = self._current_step()
        if cur is not None and cur in prog.steps:
            prog.steps.insert(prog.steps.index(cur) + 1, step)
        else:
            prog.steps.append(step)
        self._rebuild_tree(select=step)
        self.say("Added {} to target {}".format(catalog.BY_ID[kind].label.lower(), name))

    def _rename_target(self, name):
        from PySide6.QtWidgets import QInputDialog
        new, ok = QInputDialog.getText(self, "Rename target", "Name", text=name)
        new = new.strip()
        if not ok or not new or new == name:
            return
        if self.station.target(new) is not None:
            self.say("A target named {} exists already".format(new))
            return
        self.station.target(name)["name"] = new
        for p in self.station.programs:          # steps follow the rename
            for s in p.steps:
                if s.params.get("target") == name:
                    s.params["target"] = new
        self._rebuild_tree()

    def _delete_target(self, name):
        used = [s for p in self.station.programs for s in p.steps if s.params.get("target") == name]
        if used and QMessageBox.question(self, "Delete target", "{} steps use {}. Delete it anyway? They will keep "
                                         "their stored values.".format(len(used), name)) != QMessageBox.Yes:
            return
        t = self.station.target(name)
        for s in used:                           # keep the motion: copy the values into the step
            s.params.pop("target", None)
            s.params["joints"], s.params["pose"] = t["joints"], t["pose"]
        self.station.targets.remove(t)
        self._rebuild_tree()

    def _gizmo_axes(self):
        f = self.robot_panel.frame.currentText().lower()
        if f == "tool":
            return self.robot.tcp(self.robot_panel.q)[:3, :3]
        if f == "work":
            return self.station.work_frame()[:3, :3]
        return np.eye(3)

    def _toggle_gizmo(self, on):
        self.view.show_gizmo(on)
        if on:
            self.view.set_gizmo(self.robot.tcp(self.robot_panel.q), self._gizmo_axes())
            self.say("Drag the arrows to move along an axis, the rings to rotate, the centre square to move in the "
                     "screen plane. Hold Shift to snap to the jog step. Ctrl+T saves the position as a target.")

    def _gizmo_moved(self, F, final):
        q, ok = self.robot.solve_pose(F, self.robot_panel.q)
        jump = float(np.max(np.abs(np.asarray(q) - self.robot_panel.q))) if ok else 0.0
        if ok and jump < math.radians(30):         # refuse a branch flip in the middle of a drag
            self.robot_panel.set_q(q)
        elif final:
            self.say("Out of reach or at a joint limit; the robot stays at the last reachable pose")
        if final and self.view.win.gizmo_on:
            self.view.set_gizmo(self.robot.tcp(self.robot_panel.q), self._gizmo_axes())

    # ---------------------------------------------------------------- teach
    def _teach(self, kind):
        self._add_step(kind)

    def _teach_into(self, step, key):
        if key == "joints":
            step.params["joints"] = [math.degrees(v) for v in self.robot_panel.q]
        else:
            step.params["pose"] = self.robot.tcp(self.robot_panel.q).tolist()
        self._rebuild_tree(select=step)
        self.props.show_step(step)

    # ---------------------------------------------------------------- part, setup, scene
    def _demo(self):
        from .cam import trimesh
        n, size, h = 30, 120.0, 25.0
        xs = np.linspace(-size / 2, size / 2, n + 1)
        Z = lambda x, y: h * max(0.0, 1 - (x * x + y * y) / (size / 2) ** 2) + 5.0   # noqa: E731
        tris = []
        for i in range(n):
            for j in range(n):
                a, b = (xs[i], xs[j], Z(xs[i], xs[j])), (xs[i + 1], xs[j], Z(xs[i + 1], xs[j]))
                c, d = (xs[i + 1], xs[j + 1], Z(xs[i + 1], xs[j + 1])), (xs[i], xs[j + 1], Z(xs[i], xs[j + 1]))
                tris += [(a, b, c), (a, c, d)]
        self.part_tris = np.array(tris)
        self.part = (self.part_tris, trimesh(self.part_tris))
        self.station.stock = cam.stock_box(self.part_tris, 5.0)
        self.station.stock["zmin"] = 0.0
        # an EXAMPLE home (and unwind pose) in the arm configuration the dome is cut in (closed-form code 0, tool down
        # over the stock; owner 2026-12-06: home in the work configuration, no configuration change in a program)
        from . import link_limits as _ll
        hq = _ll.set_example_home(self.station, self.robot, DEMO_HOME_CODE)
        hq = self.station.home_joints(self.robot.dof) if hq is None else hq
        home = [math.degrees(v) for v in (hq if hq is not None else program.HOME[self.station.robot])]
        if hq is not None:
            self.robot_panel.set_q(np.asarray(hq, float), emit=False)
        self.station.programs = [program.Program("Program1", [
            program.Step("set_tool", {"tool": "W7"}),
            program.Step("movej", {"joints": home}),
            program.Step("comment", {"text": "Demo feeds are example values for a soft material; set the feeds "
                                             "for your stone and tools before posting"}),
            program.Step("rough_plane", {"tool": "W2", "stepdown": 8.0, "stepover": 4.0, "allowance": 1.0,
                                         "feed": 600.0}),
            program.Step("raster", {"tool": "W7", "stepover": 2.0, "feed": 600.0}),
            program.Step("movej", {"joints": home}),
        ])]
        # EXAMPLE link data, the values the skill examples use (studio.link_limits.set_example_link_data, each
        # labelled EXAMPLE in its note): link speed 25 % and travel 90 deg, the unwind pose (tool down; HOME on the
        # UR10e), a 10 s spindle run-down, a safe plane 100 mm over the stock top and a 20 mm approach. Entered only
        # where the station has none. Not the values of any cell: without them the demo's links are refused.
        from . import link_limits as _ll
        _ll.set_example_link_data(self.station)
        self._mount(self._first_tool())
        self._refresh_scene()
        self._undo_reset_due = True          # a demo is a new station: nothing before it is undone
        self._rebuild_tree()
        self.say("Demo station: a dome on a {:.0f} mm stock; the program roughs, finishes and lists a polish step. "
                 "Next: {}. ".format(size + 10, self.NEXT_GENERATE) + DEMO_EXAMPLE_NOTE)

    def _load_part(self):
        fn, _ = QFileDialog.getOpenFileName(self, "Part", "", "Part (*.stl *.npz);;STL (*.stl);;Height field (*.npz)")
        if not fn:
            return
        op = self.progress_panel.begin("Load part {}".format(Path(fn).name), keep_summary=False)
        op.handle(PE.ProgressEvent("stage", stage="read"))
        self.progress_panel.refresh(force=True)
        if self.isVisible():
            from PySide6.QtCore import QEventLoop
            QApplication.processEvents(QEventLoop.ExcludeUserInputEvents)
        try:
            try:
                tris = cam.load_part(fn)
            finally:
                self.progress_panel.end(op)
            self.part_tris = tris
            self.part = (tris, cam.trimesh(tris))
            self.station.part_path = fn
            self.station.part_model = None                 # a file part replaces a model stack
            self.station.stock = cam.stock_box(tris, 5.0)
            self._part_replaced()                          # a result made for the old part is outdated
            self.modeller.load_station()
            self._refresh_scene()
            self._rebuild_tree()
            lo, hi = tris.reshape(-1, 3).min(0), tris.reshape(-1, 3).max(0)
            self.say("Part {}: {} triangles, {:.0f} x {:.0f} x {:.0f} mm".format(Path(fn).name, len(tris),
                                                                                 *(hi - lo)))
        except Exception as e:   # noqa: BLE001
            QMessageBox.warning(self, "Part", str(e))

    def _do_setup(self, step):
        if self.part_tris is None:
            self.say("Setup needs a part")
            return
        self.station.stock = cam.stock_box(self.part_tris, float(step.params.get("stock_margin", 5.0)))
        self._refresh_scene()

    def _scene_work(self) -> np.ndarray:
        """The work frame turned with the table (the part's frame in the scene)."""
        W0 = self.station.work_frame()
        yaw = getattr(self, "_yaw", 0.0)
        W = W0.copy()
        W[:3, :3] = W0[:3, :3] @ np.array([[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0],
                                           [0, 0, 1.0]])
        return W

    def _refresh_scene(self):
        W = self._scene_work()
        self.view.set_part(self.part_tris, W)
        self.view.set_stock(self.station.stock, W)
        self.view.set_table(self.station.turntable, W)
        from . import cell_setup as _cs                 # the enclosure bodies, zones and cones of the cell
        try:
            self.view.set_cell(_cs.display(self.station))
        except (ValueError, TypeError, KeyError) as e:   # a cell entry that is not valid: its row on the page says so
            self.view.set_cell(None)
            self.say("Cell display: {}".format(e))
        if getattr(self, "cell_page", None) is not None:
            self.cell_page.set_station(self.station, self)
        self.robot_panel.work = W
        if getattr(self, "stock_run", None) is not None:      # the cut stock turns with the table too
            self._show_stock(self.sim.value(), force=True)
        self._robot_moved(self.robot_panel.q)
        self._sync_states()              # a changed stock box, work frame or table: is the result still current?

    def _toggle_table(self, on):
        self.station.turntable = {"diameter": 0.8, "height": 0.04} if on else None
        self._yaw = 0.0
        self._refresh_scene()

    def _work_centre(self):
        """Centre of the stock (else the part, else the work frame origin) in the robot base frame, metres, and the
        stock diagonal in metres (0 when there is neither)."""
        W = self.station.work_frame()
        s = self.station.stock
        if isinstance(s, dict) and all(k in s for k in ("xmin", "xmax", "ymin", "ymax", "zmin", "zmax")):
            lo = np.array([s["xmin"], s["ymin"], s["zmin"]], dtype=float)
            hi = np.array([s["xmax"], s["ymax"], s["zmax"]], dtype=float)
        elif self.part_tris is not None:
            p = np.asarray(self.part_tris, dtype=float).reshape(-1, 3)
            lo, hi = p.min(0), p.max(0)
        else:
            return W[:3, 3].copy(), 0.0
        c = (lo + hi) / 2000.0                                  # mm -> m, work frame
        return W[:3, :3] @ c + W[:3, 3], float(np.linalg.norm(hi - lo)) / 1000.0

    CELL_PAD_M = 0.2        # around the robot's joint origins and the work: the links' thickness and the spindle

    def cell_box(self, q=None):
        """The box (lo, hi; m, robot base frame) the cell view frames: the robot's joint origins and TCP at `q`
        (default the middle of the result, else the robot panel's pose), the stock or part box, the work frame
        origin, padded by CELL_PAD_M."""
        if q is None:
            q = self.sim_q[len(self.sim_q) // 2] if len(self.sim_q) else self.robot_panel.q
        tf = self.robot.link_transforms(q)
        pts = [T[:3, 3] for T in tf.values()] + [self.station.work_frame()[:3, 3]]
        w, diag = self._work_centre()
        pts += [w - diag / 2, w + diag / 2] if diag > 0 else [w]
        P = np.array(pts, dtype=float)
        return P.min(0) - self.CELL_PAD_M, P.max(0) + self.CELL_PAD_M

    def _fit_part_and_robot(self):
        """Camera on the cell: the whole robot, its spindle and the part in view (cell_box), from the usual side."""
        lo, hi = self.cell_box()
        win = self.view.win
        win.yaw, win.pitch = math.radians(-60), math.radians(28)
        win.frame_box(lo, hi)
        win.update_camera()

    def _view(self, which):
        tf = self.robot.link_transforms(self.robot_panel.q)
        pts = [T[:3, 3] for T in tf.values()] + [self.station.work_frame()[:3, 3]]
        lo, hi = np.min(pts, 0) - 0.15, np.max(pts, 0) + 0.15
        self.view.win.view(which or "keep", (lo, hi))
        self.view.win.center = (self.view.win.center + self.station.work_frame()[:3, 3]) / 2
        self.view.win.dist *= 0.95
        self.view.win.update_camera()

    # ---------------------------------------------------------------- simulate and post
    def _simulate(self, *_args, prog=None, _waited=None):
        """Generate (F5): expand the program in a worker thread, on a snapshot of the station and the program.
        Refused with the reason of window.allowed("GENERATE") (a Generate runs, the part model is being
        evaluated, the window closes). Returns True when a Generate started. `_waited`: the token of a Generate
        that waited for a detection; the detection's end calls this again with it."""
        import time
        m, G = self.machine, SM.Generate
        if _waited is not None and _waited is not self._gen_wait:
            return False                             # that Generate was cancelled or dropped meanwhile
        if _waited is None and m.is_in(G, G.PREPARING):
            self.say("Generate refused: it is already waiting for a detection. It starts when that is done.")
            return False
        ok, why = m.allowed(SM.Action.GENERATE)
        if not ok:
            f = self._gen_flight
            if m.is_in(G, G.RUNNING) and f is not None:
                why = "'{}' is still generating ({:.0f} s so far). Wait for it to finish, or cancel it (Esc).".format(
                    f["name"], time.monotonic() - f["t0"])
            self.say("Generate refused: " + why)
            return False
        prog = prog or self._current_program()
        if _waited is not None and self.modeller._needed_params(prog):
            # the detection this Generate waited for gave nothing: stop here instead of detecting without end
            self._gen_wait = None
            self._fire(SM.Event.GEN_PREP_FAILED)
            self.say("Generate refused: the detection its selections need gave no result. The Select tab has "
                     "the reason.")
            return False
        # steps that name a saved selection are refilled from it on the current part first; a selection that does
        # not resolve stops Generate here (an error, never a silent skip)
        token = object()
        errs = self.modeller.prepare_program(prog, lambda p=prog, t=token: self._simulate(prog=p, _waited=t))
        if errs is None:
            self._gen_wait = token
            self._fire(SM.Event.GEN_WAIT)
            self.say("Detecting the edges and faces the selections of '{}' refer to ...".format(prog.name))
            return False
        if errs:
            if m.is_in(G, G.PREPARING):
                self._gen_wait = None
                self._fire(SM.Event.GEN_PREP_FAILED)
            self.say("Generate refused:\n  " + "\n  ".join(errs))
            self.issues.clear()
            for e in errs:
                self.issues.addItem("ERROR  SELECTION  " + e)
            self.statusBar().showMessage("Generate refused: a selection does not resolve")
            if getattr(self, "record", None) or getattr(self, "smoke", None):
                QTimer.singleShot(0, lambda: QApplication.exit(3))
            return False
        out = self._fire(SM.Event.GEN_STARTED)
        if out.refused:
            self.say("Generate refused: " + out.refused)
            return False
        self._gen_wait = None
        self.say("Expanding '{}' on the {} ...".format(prog.name, program.ROBOTS[self.station.robot][0]))
        self._gen_count += 1
        import copy
        from . import livestock
        new_sig = livestock.signature(self.station, prog)
        live = None
        if self._stock_run is not None and self._expansion is not None and getattr(self, "_exp_sig", None):
            # a rest step gets the stock of the last simulation just before it, while the steps before it are unchanged
            live = livestock.LiveStock(self._stock_run, self._expansion, self._tools(), copy.deepcopy(self.station),
                                       program.load_robot(self.station.robot), self._exp_sig, new_sig)
        # The worker plans on a SNAPSHOT of the station and the program. An edit made while it runs never reaches
        # it, and the key the plan carries is the key of the snapshot: an edited station no longer matches it, so
        # the plan arrives marked as changed and is not posted. (Before: the worker read the live objects and the
        # key was taken from them at the end, so a plan made with the old values passed as current.)
        st_snap, prog_snap = copy.deepcopy(self.station), copy.deepcopy(prog)
        self._gen_flight = {"gen": self._gen_count, "name": prog.name, "t0": time.monotonic(), "prog": prog,
                            "sig": new_sig}
        th = QThread(self)
        # the panel's operation: one stored duration key per step (the time left rests on the last run of the same
        # step with the same robot, part and collision setting)
        ctx = "{}|{}|{}".format(self.station.robot, 0 if self.part_tris is None else len(self.part_tris),
                                int(self.collisions.isChecked()))
        self._gen_progress = self.progress_panel.begin(
            "Generate '{}'".format(prog.name), len(prog.steps),
            [PE.step_key("generate", s.kind, s.params, ctx) for s in prog.steps], on_cancel=self._cancel_generate)
        wk = Expander(st_snap, program.load_robot(st_snap.robot), prog_snap, self._tools(), self.part,
                      np.array(self.robot_panel.q, dtype=float), self.collisions.isChecked(), live,
                      gen=self._gen_count, token=self._gen_progress.token)
        wk.moveToThread(th)
        th.started.connect(wk.run)
        wk.progress.connect(self._progress)   # a bound slot runs queued in the GUI thread; a lambda would not
        wk.event.connect(self.progress_panel.on_event)
        wk.done.connect(self._generated)
        wk.done.connect(th.quit)
        self._prune_threads()
        self._threads.append((th, wk))
        self._expander = wk
        self._apply_states()
        th.start()
        return True

    def _generated(self, gen, ex, err):
        """The reply of a Generate worker. The machine decides what it is worth: installed (the Generate ran to
        its end), dropped (it was cancelled, by the user or because its inputs were replaced), or a failure. A
        cancelled or failed Generate changes nothing on screen."""
        f = self._gen_flight
        if f is None or gen != f["gen"]:
            self.say("A Generate result arrived that belongs to no running Generate; it was dropped")
            return
        self._gen_flight = None
        self._expander = None
        self._gen_failed = None                  # the rows of a Generate that made nothing: this one replaces them
        gp, self._gen_progress = self._gen_progress, None
        keep = "Nothing changed. The previous result is still shown."
        if err == Expander.CANCELLED:
            self._fire(SM.Event.GEN_STOPPED)
            self.progress_panel.end(gp, "cancel", note=keep)
            self.say("Generate cancelled: nothing changed (the previous result stays)")
            self.statusBar().showMessage("Generate cancelled")
        elif err or ex is None or not len(ex.joints()):
            self._fire(SM.Event.GEN_FAILED)
            from . import problems_ui
            rows = [] if err or ex is None else problems_ui.nothing_to_simulate(
                self.station, f["prog"], ex, self._tools(), self.part is not None)
            if rows:
                # what is missing, in one place: the Problems tab, one row per missing thing with a button that
                # adds it. The Log has every row; the progress strip and the status bar point there (UI journeys D5)
                self._gen_failed = {"prog": f["prog"], "rows": rows}
                self.progress_panel.end(gp, "fail", note="Nothing to simulate. The Problems tab says what is "
                                        "missing.", check=len(rows), on_show=self.show_problems)
                self.say("Generate failed (the previous result stays): nothing to simulate in '{}':\n  ".format(
                    f["name"]) + "\n  ".join("{}: {}".format("Whole program" if p.step is None else "Step {}".format(p.step + 1),
                                               p.text) for p in rows))
                self.statusBar().showMessage("Generate failed: nothing to simulate in '{}'. The Problems tab says "
                                             "what is missing.".format(f["name"]))
                pp = getattr(self, "problems_panel", None)
                if pp is not None:
                    pp.refresh(True)
                    fw = QApplication.focusWidget()
                    if fw is None or not self.bottom_tabs.isAncestorOf(fw):   # never moves the keyboard focus
                        self.show_tab(pp)
            else:
                self.progress_panel.end(gp, "fail", note="Nothing changed. The Log tab has the reason.")
                self.say("Generate failed (the previous result stays):\n" + (err or "nothing to simulate"))
            if getattr(self, "record", None) or getattr(self, "smoke", None):   # batch modes never hang
                out = self.record[0] if getattr(self, "record", None) else str(Path(self.smoke[0]).parent)
                Path(out).mkdir(parents=True, exist_ok=True)
                Path(out, "log.txt").write_text(self.log.toPlainText())
                QApplication.exit(3)
        else:
            out = self._fire(SM.Event.GEN_FINISHED, payload=(ex, f["prog"], f["sig"], None))
            if not out.has(SM.Act.INSTALL_RESULT):       # cancelled just before the worker finished: dropped
                self.progress_panel.end(gp, "cancel", note=keep)
                self.statusBar().showMessage("Generate cancelled")
            else:
                refused = sum(1 for e in ex.errors if "link refused" in e)
                check = len(ex.errors) + (1 if ex.unreachable else 0)
                self.progress_panel.end(gp, facts=[
                    "{} steps".format(len(f["prog"].steps)),
                    "{:,} moves between cuts refused".format(refused) if refused else "",
                    "{:,} points out of reach".format(ex.unreachable) if ex.unreachable else "",
                    "{:,} points on the path".format(len(ex.joints()))], check=check, on_show=self.show_problems)
        self._prune_threads()
        self._apply_states()

    def _cancel_generate(self):
        """Cancel the running Generate: the expansion stops at its next step or worker wait, the worker processes
        running its jobs are stopped, the previous result stays. Returns True when it was told to stop."""
        out = self._fire(SM.Event.CANCEL_GENERATE)
        if out.refused:
            self.statusBar().showMessage("Cancel: " + out.refused, 6000)
        return not out.refused

    def _progress(self, text):
        self.statusBar().showMessage(text)

    def _install_result(self, ex, prog, sig, loaded_run=None):
        """Put a plan on screen: a Generate that ran to its end, an opened result or a replay (the machine's
        INSTALL_RESULT). The stock run of the plan before it is cleared already."""
        self._expansion = ex
        self._expanded_prog = prog
        self._exp_sig = sig                 # what this plan was made from (livestock)
        self._posted_key = None
        if getattr(ex, "has_errors", False) and self.machine.is_in(SM.Result, SM.Result.FRESH):
            self._fire(SM.Event.RESULT_HAS_ERRORS)
        for m in ex.messages:
            self.say("  " + m)
        self._show_issues(ex)
        self._sync_states()                 # edited while it was generated: it arrives marked as changed
        if self.machine.is_in(SM.Result, SM.Result.STALE):
            self.say("This result was made from the program as it was when Generate started. It is shown, not "
                     "posted. Generate again (F5).")
        self._update_checklist()
        self.generated.emit(ex)
        q = ex.joints()
        self.sim_q = q
        self.sim_seg_end = np.cumsum([len(s.q) for s in ex.segments])
        self._sim_seg = -1
        pts = np.vstack([s.tcp for s in ex.segments])
        feed = np.concatenate([s.feed for s in ex.segments])
        ok = np.concatenate([s.ok for s in ex.segments])
        self.view.set_path(pts, feed, ok)
        self.view.set_pieces(getattr(ex, "pieces", []), self.station.work_frame())   # freed by wire cuts
        self.traj.set_data(q, self.robot.lower, self.robot.upper, list(self.sim_seg_end[:-1]), feed)
        self.sim.blockSignals(True)
        self.sim.setRange(0, len(q) - 1)
        self.sim.setValue(0)
        self.sim.blockSignals(False)
        self._scrub(0)
        self.say("Simulation ready: {} robot samples, {} unreachable. Press play or drag the bar.".format(
            len(q), ex.unreachable))
        if ex.key:
            self._post(show_only=True)
        else:                                    # a replayed program or a stale result: replay only
            self.output.setPlainText("; {}: replay only, not posted\n".format(ex.origin or "loaded plan"))
        if loaded_run is not None:               # a saved result brings its stock run: no new stock simulation
            self._stock_run = loaded_run
            self._fire(SM.Event.STOCK_LOADED)
            self._update_step_feeds()
            self._stock_shown = None
            if self.stock_box.isChecked():
                self._show_stock(self.sim.value(), force=True)
        elif self.stock_box.isChecked():
            if getattr(self, "record", None):
                self._after_stock = self._record_after_stock
            if self._start_stock() and getattr(self, "record", None):
                return                           # the recording starts when the stock run is in
            self._after_stock = None
        if getattr(self, "record", None):
            QTimer.singleShot(800, self._record_frames)
        elif getattr(self, "smoke", None):
            QTimer.singleShot(300, self._smoke_capture)
        else:
            self.btn_play.setChecked(True)

    def _smoke_capture(self):
        """--smoke: scrub to the given fraction, grab the window from the screen, write the log, quit."""
        out, frac = self.smoke
        self.sim.setValue(int(self.sim.maximum() * frac))
        QApplication.processEvents()

        def grab():
            g = self.frameGeometry()
            pm = QApplication.primaryScreen().grabWindow(0, g.x(), g.y(), g.width(), g.height())
            pm.save(out)
            Path(out).with_suffix(".log.txt").write_text(self.log.toPlainText())
            QApplication.quit()
        QTimer.singleShot(1500, grab)

    def _record_frames(self):
        """--record DIR N: N evenly spaced frames of the simulation, the 3D view only, as DIR/frame_000.png ...
        (docs/media/frames_to_gif.py turns them into a GIF)."""
        out, n = self.record
        Path(out).mkdir(parents=True, exist_ok=True)
        for d in self.findChildren(QDockWidget):          # the 3D view alone, as large as the window
            d.hide()
        for tb in self.findChildren(QToolBar):
            tb.hide()
        QApplication.processEvents()
        self._fit_part_and_robot()
        if self.stock_run is not None:          # the cut stock is the subject: closer, centred on the work
            win = self.view.win
            c, diag = self._work_centre()
            win.center = 0.25 * win.center + 0.75 * c
            win.dist = max(0.5, 3.0 * diag) if diag > 0 else win.dist * 0.45
            win.update_camera()
        idx = [int(round(v)) for v in np.linspace(0, self.sim.maximum(), n)]
        state = {"k": 0}
        cont = self.view_container

        def shot():
            k = state["k"]
            if k >= len(idx):
                Path(out, "log.txt").write_text(self.log.toPlainText())
                QApplication.quit()
                return
            self.sim.setValue(idx[k])
            QApplication.processEvents()

            def grab():
                tl = cont.mapToGlobal(cont.rect().topLeft())
                pm = QApplication.primaryScreen().grabWindow(0, tl.x(), tl.y(), cont.width(), cont.height())
                pm.save(str(Path(out) / "frame_{:03d}.png".format(k)))
                state["k"] += 1
                QTimer.singleShot(30, shot)
            QTimer.singleShot(120, grab)
        shot()

    def _demo_five_axis(self):
        """Built-in example: the dome, a raster pass and a 5-axis ball surfacing pass."""
        self._demo()
        prog = self.station.programs[0]
        ball = next((t for t in self.tool_lib if t.kind == lc.ToolKind.BallEndMill and 4 <= t.diameter <= 12), None)
        if ball is not None:
            prog.steps.insert(len(prog.steps) - 1,
                              program.Step("surfacing5", {"tool": ball.id, "stepover": 4.0, "feed": 600.0}))
        self._undo_reset_due = True          # part of the example, not an edit
        self._rebuild_tree()
        self.say("Example: dome with raster and 5-axis surfacing. Next: {}. ".format(self.NEXT_GENERATE)
                 + DEMO_EXAMPLE_NOTE)

    def _example_dome(self):
        """Examples > Dome: a new station as at start-up (the UR10e, the built-in tools, no turntable, no cell data),
        then the dome program. Nothing of the station shown before stays: its tool library, robot, table, cable and
        controller entries go with it (UI journeys D2, 2026-12-05: a disc example left every milling card "no tool")."""
        if not self._discard_ok("Open the Dome example"):
            return
        self._gen_failed = None
        self.station = program.Station()
        self._fire(SM.Event.STATION_REPLACED)       # the plan, the stock run and a Generate in flight go
        self.part = self.part_tris = None
        self._yaw = 0.0
        self.view.set_path(None, None)
        self.view.set_pieces([], self.station.work_frame())
        self.table_box.blockSignals(True)
        self.table_box.setChecked(False)
        self.table_box.blockSignals(False)
        self._load_builtin_tools()
        self._set_robot(self.station.robot, first=True)
        self._demo_five_axis()
        self.modeller.load_station()
        self._view("iso")
        self._station_path = ""
        self._mark_saved()
        self.station_changed.emit()

    def _teach_smoke(self, out):
        """--teach-smoke: turn the TCP handle on, drag the z arrow 80 mm down and the z ring 30 deg through the same
        code path as the mouse, save two targets, add a move to each, capture, quit."""
        self.act_gizmo.setChecked(True)
        self._toggle_gizmo(True)
        win = self.view.win
        QApplication.processEvents()
        cam = win.camera_model()
        g = win.gizmo
        L = g.length(cam)
        o = g.frame[:3, 3]
        self._save_target("approach")
        for k, delta in ((2, -0.08),):
            a = g.handle_frame()[:3, k]
            p0, _ = cam.project(o + a * L * 0.7)
            p1, _ = cam.project(o + a * (L * 0.7 + delta))
            assert g.begin(cam, *p0), "the z arrow was not picked"
            F = g.drag(cam, *p1)
            self._gizmo_moved(F, True)
            g.end()
        self._save_target("cut_start")
        self._target_step("movej", "approach")
        self._target_step("movel", "cut_start")
        moved = np.linalg.norm(np.asarray(self.station.target("cut_start")["pose"])[:3, 3] -
                               np.asarray(self.station.target("approach")["pose"])[:3, 3])
        self.say("teach smoke: handle drag moved the TCP {:.1f} mm".format(moved * 1000))

        def grab():
            g2 = self.frameGeometry()
            QApplication.primaryScreen().grabWindow(0, g2.x(), g2.y(), g2.width(), g2.height()).save(out)
            Path(out).with_suffix(".log.txt").write_text(self.log.toPlainText())
            Path(out).with_suffix(".lcs.json").write_text(self.station.to_json())
            QApplication.quit()
        QTimer.singleShot(1200, grab)

    def _teach_record(self, out):
        """--teach-record DIR: the teach smoke as frames of the whole window. Saves a target, drags the z arrow down,
        the x arrow along and the z ring through 30 deg (the mouse code path), saves a second target, adds a joint
        and a linear move to the two, then goes to each target. DIR/frame_000.png ..."""
        Path(out).mkdir(parents=True, exist_ok=True)
        self.act_gizmo.setChecked(True)
        self._toggle_gizmo(True)
        win = self.view.win
        QApplication.processEvents()
        win.center = self.robot.tcp(self.robot_panel.q)[:3, 3].copy()     # the tool tip in the middle, closer
        win.dist *= 0.55
        win.update_camera()
        QApplication.processEvents()
        cam = win.camera_model()
        g = win.gizmo
        acts = []                                  # each entry is one frame: a callable run before the grab

        def hold(n):
            acts.extend([lambda: None] * n)

        def drag(kind, k, amount, n):
            box = {}

            def start():
                L = g.length(cam)
                H = g.handle_frame()
                o = H[:3, 3]
                if kind == "arrow":
                    a = H[:3, k]
                    box["pt"] = lambda t: cam.project(o + a * (L * 0.7 + amount * t))[0]
                else:
                    i, j = [m for m in range(3) if m != k]
                    R = L * g.RING
                    box["pt"] = lambda t: cam.project(o + R * (math.cos(amount * t) * H[:3, i] +
                                                               math.sin(amount * t) * H[:3, j]))[0]
                if not g.begin(cam, *box["pt"](0.0)):
                    raise RuntimeError("teach record: the {} {} was not picked".format(kind, k))
                self.view.highlight_gizmo(g.mode)
            acts.append(start)
            for s in range(1, n + 1):
                def step(t=s / n, last=(s == n)):
                    F = g.drag(cam, *box["pt"](t))
                    if F is not None:
                        self._gizmo_moved(F, last)
                    if last:
                        g.end()
                        self.view.highlight_gizmo(None)
                acts.append(step)

        hold(4)
        acts.append(lambda: self._save_target("approach"))
        hold(3)
        drag("arrow", 2, -0.10, 14)
        hold(2)
        drag("arrow", 0, 0.12, 14)
        hold(2)
        drag("ring", 2, math.radians(30), 12)
        hold(2)
        acts.append(lambda: self._save_target("cut_start"))
        hold(3)
        acts.append(lambda: self._target_step("movej", "approach"))
        acts.append(lambda: self._target_step("movel", "cut_start"))
        hold(3)
        acts.append(lambda: self._goto_target("approach"))
        hold(5)
        acts.append(lambda: self._goto_target("cut_start"))
        hold(5)
        state = {"k": 0}

        def shot():
            k = state["k"]
            if k >= len(acts):
                Path(out, "log.txt").write_text(self.log.toPlainText())
                Path(out, "station.lcs.json").write_text(self.station.to_json())
                QApplication.quit()
                return
            try:
                acts[k]()
            except Exception as e:   # noqa: BLE001
                self.say(str(e))
                self._batch_exit_on_error()
                return
            QApplication.processEvents()

            def grab():
                g2 = self.frameGeometry()
                QApplication.primaryScreen().grabWindow(0, g2.x(), g2.y(), g2.width(), g2.height()).save(
                    str(Path(out) / "frame_{:03d}.png".format(k)))
                state["k"] += 1
                QTimer.singleShot(20, shot)
            QTimer.singleShot(90, grab)
        shot()

    def _play(self, on):
        if on and not len(self.sim_q):               # nothing to play: the button does not stay down
            self.statusBar().showMessage(self.machine.allowed(SM.Action.PLAY)[1] or "There is nothing to play.", 5000)
            self.btn_play.setChecked(False)
            return
        self.btn_play.setIcon(self.style().standardIcon(QStyle.SP_MediaPause if on else QStyle.SP_MediaPlay))
        if on and len(self.sim_q):
            if self.sim.value() >= self.sim.maximum():
                self.sim.setValue(0)
            self.timer.start(30)
        else:
            self.timer.stop()

    def _tick(self):
        v = self.sim.value() + self.sim_speed.currentData()
        if v >= self.sim.maximum():
            v = self.sim.maximum()
            self.btn_play.setChecked(False)
        self.sim.setValue(v)

    def _scrub(self, i):
        if not len(self.sim_q):
            return
        i = int(min(max(i, 0), len(self.sim_q) - 1))
        q = self.sim_q[i]
        robot = self.robot
        k = int(np.searchsorted(self.sim_seg_end, i, side="right"))
        if k != self._sim_seg and k < len(self.expansion.segments):   # tool of this segment: TCP and cylinder
            self._sim_seg = k
            seg = self.expansion.segments[k]
            robot.tcp_offset = seg.tcp_offset
            self._mount(self._tools().get(seg.tool))
            robot.tcp_offset = seg.tcp_offset
            self.sim_label.setToolTip(seg.label)
        self._turn_part(k, i)
        self._pose_origin = "simulation frame"           # not a jogged pose (the Cell setup page will not teach it)
        self.robot_panel.set_q(q, emit=False)
        self.view.update_robot(robot.link_transforms(q), robot.tcp(q))
        if getattr(self.view, "_alert", False):         # the simulation shows its own red samples; the jog check
            self._jog_seq += 1                          # result belongs to the jogged pose, not this one
            self.view.set_robot_alert(False)
            self.robot_panel.contact.setText("")
        n = len(self.sim_q)
        need = self.sim_label.fontMetrics().horizontalAdvance("{0}/{0}".format(n)) + 2
        if self.sim_label.minimumWidth() < need:            # the counter never cut ("101/4869" in 35 px, journeys)
            self.sim_label.setMinimumWidth(need)
        self.sim_label.setText("{}/{}".format(i + 1, n))
        self.traj.set_cursor(i)
        self._show_stock(i)

    def _turn_part(self, k: int, i: int):
        """Turn the part with the table to the angle of sample i: Segment.e1 holds it per sample (it changes within a
        segment when the table is driven as E1), else the segment's yaw."""
        segs = self.expansion.segments
        if k >= len(segs):
            return
        seg = segs[k]
        j = i - (int(self.sim_seg_end[k - 1]) if k > 0 else 0)
        e = float(seg.e1[j]) if seg.e1 is not None and 0 <= j < len(seg.e1) else float(seg.yaw)
        if abs(e - getattr(self, "_yaw", 0.0)) > 1e-9:
            self._yaw = e
            W = self._scene_work()
            self.view.set_part(self.part_tris, W)
            self.view.set_stock(self.station.stock, W)
            self.view.set_table(self.station.turntable, W)
            self.robot_panel.work = W
            if getattr(self, "stock_run", None) is not None:
                self._show_stock(i, force=True)

    def _stop(self):
        self.btn_play.setChecked(False)
        self.sim.setValue(0)

    def closeEvent(self, e):
        """Closing stops every worker this window started and waits for it: each is told to stop (its cancel
        token), then its thread is waited for. A thread still running after the wait is parked (_park: kept alive,
        never destroyed running), named on stderr, and waited for again when the process exits (drain_orphans)."""
        import time
        if not self.machine.is_in(SM.Window, SM.Window.CLOSING, SM.Window.CLOSED) and \
                not self._discard_ok("Close the window"):
            e.ignore()
            return
        self._save_layout()
        self._fire(SM.Event.CLOSE, quiet=True)       # Generate, stock run, process check: told to stop
        self.timer.stop()
        self._jog_timer.stop()
        self.modeller.shutdown()
        t_end = time.monotonic() + self.CLOSE_WAIT_S
        slow = list(getattr(self.modeller, "parked", []))
        self._jog_worker.cancel.set()                 # told first: it stops at its next stage while the rest wait
        self._jog_thread.quit()
        for th, wk in list(self._threads):
            if hasattr(wk, "cancel"):
                wk.cancel.set()
            th.quit()
        for th, wk in list(self._threads):
            if not th.wait(int(max(0.05, t_end - time.monotonic()) * 1000)):
                slow.append(type(wk).__name__)
                _park(th, wk)                         # outlives the window instead of being destroyed running
        if not self._jog_thread.wait(int(self.JOG_CLOSE_WAIT_S * 1000)):
            slow.append("JogChecker")
            _park(self._jog_thread, self._jog_worker)
        self._threads = []
        self.close_report = {"still_running": slow}
        if slow:
            print("lithocam studio: still running after the close wait: " + ", ".join(slow) +
                  " (told to stop; the process waits for them before it exits)", file=sys.stderr)
        self._fire(SM.Event.CLOSED, quiet=True)
        super().closeEvent(e)

    # ---------------------------------------------------------------- controller profile (lithocam.controller)
    def _controller_refresh_ui(self):
        f = getattr(self.props, "_controller_refresh", None)
        if f is not None:
            try:
                f()
            except RuntimeError:        # the Station page was replaced
                pass

    def _controller_unlock(self) -> bool:
        """Edit controller limits: explain what a wrong limit does and ask. Yes unlocks the fields."""
        if not controller.uses_limits(controller.native_dialect(self.station.robot)):
            return False
        if self._confirm("Edit controller limits", "A limit above what the controller takes makes the controller "
                         "refuse a module. A limit that is too low or a wrong naming cuts the program in "
                         "parts at the wrong places or with names the controller rejects.\nAfter an edit the profile "
                         "is 'edited' until a dry run is recorded. Edit the limits?"):
            self._ctl_unlocked = True
            self._controller_refresh_ui()
            return True
        return False

    def _controller_apply(self, field: str, value):
        """Apply one field of the profile (the fields are unlocked only after the confirmation)."""
        if not getattr(self, "_ctl_unlocked", False):
            self.say("Controller limits are locked: press Edit controller limits first")
            return
        try:
            self.station.controller = controller.change(controller.of_station(self.station), {field: value},
                                                        allow_change_limits=True)
        except controller.ControllerError as e:
            self.say("Controller limits: " + str(e))
            return
        self._controller_refresh_ui()
        self._update_checklist()

    def _controller_generation(self, generation: str) -> bool:
        """Choose the KUKA controller generation: loads that generation's suggested limits and records the switch. An
        edited profile asks first (its limits are replaced; they stay in the history)."""
        prof = controller.of_station(self.station)
        if prof.get("generation") == generation:
            return True
        if prof["state"] in ("edited", "dry-run passed") and not self._confirm(
                "Switch controller generation", "Switching to {} loads its suggested limits and replaces the {} "
                "profile{} (kept in the history). A dry run passed for {} does not count for {}. Switch?".format(
                    generation, prof["state"], "" if prof["state"] == "edited" else " with its recorded dry run",
                    prof.get("generation") or "no generation", generation)):
            return False
        try:
            self.station.controller = controller.set_generation(prof, generation)
        except controller.ControllerError as e:
            self.say("Controller generation: " + str(e))
            return False
        self._ctl_unlocked = False
        self.say("Controller generation {}: suggested limits loaded".format(generation))
        self._fill_dialects()
        self._controller_refresh_ui()
        self._update_checklist()
        self._cell_page_refresh()
        return True

    def _controller_restore(self):
        self.station.controller = controller.restore(controller.of_station(self.station))
        self._ctl_unlocked = False
        self.say("Controller limits restored to the suggested default")
        self._controller_refresh_ui()

    def _controller_dry_run(self, folder=None):
        """Build the dry run package, read it back, and save its files into a folder."""
        from . import dryrun
        try:
            d = dryrun.build(self.station, self.robot)
        except controller.ControllerError as e:
            self.say("Dry run: " + str(e))
            return None
        self.station.controller = controller.record_package(controller.of_station(self.station), d.info())
        self.say("Dry run package {}: {} parts, {} lines; read-back: {}".format(d.name, d.parts, d.lines,
                                                                              "; ".join(d.readback)))
        folder = folder or QFileDialog.getExistingDirectory(self, "Save the dry run package")
        if folder:
            from . import pagebundle
            try:        # always paged: one program folder <folder>/<name>/, read back whole (pagebundle)
                b = pagebundle.dry_run_bundle(self.station, self.robot, d, Path(folder) / d.name)
                saved = [str(Path(b.folder) / b.wrapper)] + [str(Path(b.folder) / p.file) for p in b.pages]
                self.say(b.message())
            except program.PostRefused as e:
                self.say("Dry run package not saved: " + str(e).replace("not posted: ", "", 1))
                self._controller_refresh_ui()
                return d
            for f in saved:
                self.say("Saved {}".format(f))
            self.say("Load it on the controller or its simulator at reduced override, then press Record outcome.")
        self._controller_refresh_ui()
        return d

    def _controller_record(self, outcome: str, where: str, module=None, note: str = "") -> bool:
        try:
            self.station.controller = controller.record_dry_run(controller.of_station(self.station), outcome, where,
                                                                module=module, note=note)
        except controller.ControllerError as e:
            self.say("Dry run: " + str(e))
            return False
        self.say("Dry run recorded: {}".format(controller.confidence(controller.of_station(self.station))
                                                if outcome == "loaded and ran" else "refused at module {}".format(
                                                    module)))
        self._ctl_unlocked = False
        self._controller_refresh_ui()
        return True

    def _controller_record_dialog(self):
        dlg = QDialog(self)
        dlg.setWindowTitle("Record the dry run outcome")
        f = QFormLayout(dlg)
        where = QLineEdit()
        where.setPlaceholderText("controller simulator name or the controller")
        res = QComboBox()
        res.addItem("Loaded and ran", "loaded and ran")
        res.addItem("Refused at module ...", "refused")
        mod = QSpinBox()
        mod.setRange(1, 999)
        note = QLineEdit()
        f.addRow("Where it was run", where)
        f.addRow("Outcome", res)
        f.addRow("Module number", mod)
        f.addRow("Note", note)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)
        f.addRow(bb)
        if dlg.exec() == QDialog.Accepted:
            self._controller_record(res.currentData(), where.text(), int(mod.value()), note.text())

    def _controller_export(self, path=None):
        fn = path or QFileDialog.getSaveFileName(self, "Export controller profile", "controller_profile.json",
                                                 "controller profile (*.json)")[0]
        if fn:
            controller.export_profile(controller.of_station(self.station), fn)
            self.say("Controller profile exported to {}".format(fn))

    def _controller_import(self, path=None):
        fn = path or QFileDialog.getOpenFileName(self, "Import controller profile", "",
                                                 "controller profile (*.json)")[0]
        if not fn:
            return
        if not self._confirm("Import controller profile", "Importing changes the controller limits and sets the "
                             "state to 'edited' (a dry run recorded in the file for this robot and dialect keeps "
                             "its pass). Import it?"):
            return
        try:
            self.station.controller = controller.import_profile(controller.of_station(self.station), fn,
                                                                allow_change_limits=True)
        except controller.ControllerError as e:
            self.say("Import: " + str(e))
            return
        self.say("Controller profile imported: {}".format(controller.confidence(controller.of_station(self.station))))
        self._controller_refresh_ui()
        self._update_checklist()
        self._cell_page_refresh()

    def _confirm(self, title: str, text: str) -> bool:
        """Ask the user to acknowledge a post gate warning (default No)."""
        return QMessageBox.question(self, title, text, QMessageBox.Yes | QMessageBox.No,
                                    QMessageBox.No) == QMessageBox.Yes

    def _cable_refusal_choice(self, e) -> str:
        """A refusal for the cable allowance (PostRefused.place names a cable_ field): ask what to do. "enter"
        opens the field, "sim" posts SIMULATION ONLY (owner 2026-12-04), "" cancels (default)."""
        place = getattr(e, "place", None)
        cable_place = bool(place and place[0] == "station" and str(place[1].get("name", "")).startswith("cable_"))
        # required cell data not entered (cable, E1, body clearance; PostRefused.sim_only), or a refusal naming a cable
        # field (the dialog's own rule before the merge with dev/paged-posts): the sim-only post runs every check again
        if not (getattr(e, "sim_only", False) or cable_place):
            return ""
        from . import cable_ui
        raw = str(e).replace("not posted: ", "", 1)
        raw = raw[:1].upper() + raw[1:]
        # plain sentences first (no cell data keys); the text with the keys is the details, and the Log has it
        box = QMessageBox(QMessageBox.Warning, "Cable allowance not entered",
                          cable_ui.plain_refusal(raw)
                          + "\n\nPost for simulation only? The file is marked SIMULATION ONLY - NOT FOR MACHINING.",
                          QMessageBox.NoButton, self)
        box.setDetailedText(raw)
        b_enter = box.addButton("Enter it now", QMessageBox.AcceptRole)
        b_sim = box.addButton("Post SIMULATION ONLY", QMessageBox.DestructiveRole)
        box.addButton(QMessageBox.Cancel)
        box.setDefaultButton(b_enter)
        box.exec()
        return {b_enter: "enter", b_sim: "sim"}.get(box.clickedButton(), "")

    def _open_refusal_place(self, e) -> None:
        """Open the field a refusal names (PostRefused.place): the Station page with the field in view, red, its
        Advanced part open when it is there, and the keyboard focus on it."""
        place = getattr(e, "place", None)
        if not place:
            return
        from . import problems_ui
        why = str(e).replace("not posted: ", "", 1).split("\n")[0]
        try:
            target = problems_ui.open_fix(self, None, problems_ui.Fix(why, tuple(place)))
        except Exception as x:     # noqa: BLE001 - the refusal text in the Log still says what to enter
            self.say("  (could not open the field: {})".format(x))
            return
        cab = getattr(getattr(self, "props", None), "cable", None)
        if place[0] == "station" and cab is not None and callable(getattr(cab, "reveal", None)):
            cab.reveal(str(place[1].get("name", "")), why)
        self._refusal_opened = target is not None

    def _mark_refusal_place(self, e) -> None:
        """The preview post's refusal (Simulate, before Post is pressed): the field it names red on the Station
        page when that page is shown, with "Post will refuse". No selection, no focus."""
        place = getattr(e, "place", None)
        props = getattr(self, "props", None)
        if not place or place[0] != "station" or getattr(props, "_shown", (None,))[0] != "station":
            return
        cab = getattr(props, "cable", None)
        if cab is None or not callable(getattr(cab, "reveal", None)):
            return
        why = str(e).replace("not posted: ", "", 1).split("\n")[0]
        try:
            cab.reveal(str(place[1].get("name", "")), why, will=True)
        except RuntimeError:          # the group of a page that was replaced meanwhile
            pass

    def _post(self, show_only=False, prog=None):
        """Post (Ctrl+P). The post gate is _post_run and is unchanged. A refusal is shown beside the Post button
        (window.why_label) as well as in the Log tab and the Posted program tab."""
        n = len(self.log.toPlainText())
        try:
            if show_only:
                return self._post_run(True, prog)
            self._post_refusal = ""
            self._refusal_opened = False
            self._post_run(False, prog)
        except Exception as e:      # noqa: BLE001 - no raw exception leaves Post (audit 2026-12-05 round 4)
            self.say("Not posted: {}: {}".format(type(e).__name__, e))
            self.output.setPlainText("; not posted: {}: {}\n".format(type(e).__name__, e))
            if show_only:
                return None
        tail = self.log.toPlainText()[n:].splitlines()
        self._post_refusal = next((ln for ln in tail if ln.startswith("Not posted")), "")
        if self._post_refusal:
            # nothing is deleted (owner 2026-12-05): an older program of this program at the file it was last saved
            # to in this session, or its numbered parts, is named in the Log and the Posted program tab
            p_ = prog or self._expanded_prog
            name_ = getattr(p_, "name", "")
            note = program.older_program_note(getattr(self, "_post_files", {}).get(name_), name_)
            if note and note not in self._post_refusal:     # a refused save names it in its own line already
                self.say(note)
                self.output.setPlainText(self.output.toPlainText().rstrip("\n") + "\n; " + note + "\n")
            # a whole sentence and its place (the Log keeps every line of it)
            self._post_refusal = self.refusal_pointer(self._post_refusal)
            self.statusBar().showMessage(self._post_refusal)          # stays until the next message
            # the problem behind the refusal, in words, where the user can fix it: the Problems tab in front with
            # its first Blocked row selected and open (no dialog beyond Post's own questions). A refusal that names
            # its field (the cable allowance) has opened that field instead and keeps the focus there
            pp = getattr(self, "problems_panel", None)
            if pp is not None and callable(getattr(pp, "refresh", None)):
                pp.refresh(True)
            if (pp is not None and not getattr(self, "_refusal_opened", False)
                    and callable(getattr(pp, "reveal_first_blocked", None))):
                pp.reveal_first_blocked()
        self._apply_states()

    def _post_run(self, show_only=False, prog=None):
        m = self.machine
        self._sync_states()
        if not m.is_in(SM.Generate, SM.Generate.IDLE):
            self.say("Not posted: '{}' is generating; post when it has finished".format(
                (self._gen_flight or {}).get("name", "the program")))
            return
        if self.expansion is None:
            self.say("Simulate first: the post uses the verified joint solutions")
            return
        if getattr(self.expansion, "origin", "") and not self.expansion.key:
            self.say("Not posted: {} is replayed only (a posted program or a stale result). Generate, then "
                     "post.".format(self.expansion.origin))
            return
        prog = prog or self._expanded_prog
        ex = self.expansion
        if ex.key != program.station_key(self.station, prog, bool(ex.collisions)):
            self.say("Not posted: '{}' changed (or is not the simulated program) since the last simulation. "
                     "Simulate it again, then post.".format(prog.name))
            self.output.setPlainText("; not posted: the program changed since it was simulated\n")
            return
        if ex.has_errors:
            errs = [i.message for i in ex.issues if i.severity == "error"]
            self.say("Not posted: {} error(s) must be fixed first:\n  ".format(len(errs)) + "\n  ".join(errs))
            self.output.setPlainText("; not posted:\n" + "\n".join("; " + e for e in errs) + "\n")
            return
        # the operation states: the part or the tools were replaced since, the part model is being evaluated, or the
        # stock run whose leftover check feeds this post is still working (window.allowed("POST"))
        ok, why = m.allowed(SM.Action.POST)
        if not ok and prog is self._expanded_prog:
            self.say("Not posted: " + why)
            self.output.setPlainText("; not posted: {}\n".format(why))
            return
        # leftover gate (lithocam.leftovermap.post_gate): the map on screen is of this expansion's stock run (a new
        # Generate clears both). A gouge beyond the stage tolerance refuses the post; no map, or a stock cell
        # coarser than the tolerance, does not block and is said
        from .. import leftovermap as _LM
        self.leftover_check = chk = _LM.post_gate(getattr(self, "leftover", None))
        if chk["blocks"]:
            self.say("Not posted: " + chk["message"].replace("not posted: ", "", 1) +
                     ". Fix the toolpath and generate again.")
            self.output.setPlainText("; " + chk["message"] + "\n")
            self.show_tab(self.issues)
            return
        if not show_only:
            self.say("Post: " + chk["message"])
        dialect = self.post_box.currentData()
        files = None
        recs = ex.records
        allow_ur = False
        sim_only = False
        cable_sim = False       # round 11: the cell-data note only after a cable SIMULATION ONLY answer
        if True:     # every dialect, G-code included (audit 2026-12-05), goes through the post gate (block kept)
            # the robot post gate (program.gate_records): unreachable samples and a plan without collision checks
            # post only after the user acknowledges them; the acknowledgement goes into the program header
            allow_ur = allow_nc = bool(show_only)     # the preview after Generate asks nothing and saves nothing
            if ex.unreachable and not show_only:
                allow_ur = self._confirm("Unreachable samples", "{} robot samples are unreachable or colliding. "
                                         "Post anyway? The program header records it.".format(ex.unreachable))
            if not ex.collisions and not show_only:
                allow_nc = self._confirm("No collision check", "This plan was generated without collision checks "
                                         "(the Collisions box was off). Post it anyway? The program header records "
                                         "it. Otherwise turn Collisions on and generate again.")
            try:
                recs = program.gate_records(self.station, ex, allow_ur, allow_nc, self._tools())
            except program.PostRefused as e:
                choice = "" if show_only else self._cable_refusal_choice(e)
                if choice == "sim":
                    # owner 2026-12-04: a missing cable allowance is a warning for a simulation-only post
                    try:
                        recs = program.gate_records(self.station, ex, allow_ur, allow_nc, self._tools(),
                                                    cable_sim_only=True)
                        sim_only = cable_sim = True
                    except program.PostRefused as e2:
                        e = e2
                        choice = ""
                if choice != "sim" and show_only:
                    # the preview Simulate runs, before Post is pressed: what Post will do. The field stays red
                    # and the Problems row Blocked; the selection and the keyboard focus stay where they are
                    rest = str(e).replace("not posted: ", "", 1)
                    self.say("Post will refuse: " + rest)
                    self.output.setPlainText("; post will refuse: " + rest.replace("\n", "\n; ") + "\n")
                    self._mark_refusal_place(e)
                    return
                if choice != "sim":
                    self.say("Not posted: " + str(e).replace("not posted: ", "", 1))
                    self.output.setPlainText("; " + str(e).replace("\n", "\n; ") + "\n")
                    self._open_refusal_place(e)
                    return
        if dialect == "gcode":
            # a CNC machine file: tip positions and tool axes read back from the G-code by forward kinematics
            mfile = self.gcode_machine or str(_examples_dir().parent / "gcode_machines" / "generic_3axis.json")
            warn = []
            try:
                texts = post.write_files(recs, "gcode", machine=mfile,
                                         work_frame=self.station.work_frame(), warnings=warn)
            except Exception as e:     # a refusal, a missing machine file or any writer error: never raw
                self.say("Not posted (G-code, {}): {}".format(Path(mfile).name, e))
                self.output.setPlainText("; not posted: {}\n".format(e))
                return
            text = "\n".join(texts)
            try:
                chk = post.compare_gcode(recs, texts, machine=mfile,
                                         work_frame=self.station.work_frame(), account=True)
                why = "" if chk.ok else "{} of {} points read back, tip {:.4f} mm, axis {:.3f} deg{}".format(
                    chk.matched, chk.n, chk.max_tip_err, chk.max_axis_err,
                    "; " + chk.unaccounted if chk.unaccounted else "")
            except Exception as e:                 # a word the reader does not model (GcodeError), any reader error
                why = "{}: {}".format(type(e).__name__, e) if not isinstance(e, ValueError) else str(e)
            if why:
                # claim C3 (audit 2026-12-05): a program that does not read back equal to the plan is refused and
                # nothing is written; the Posted program tab says why
                self.say("Not posted (G-code, {}): the program does not read back equal to the plan: read-back FAIL "
                         "({})".format(Path(mfile).name, why))
                self.output.setPlainText("; not posted: read-back FAIL ({})\n".format(why))
                return
            same = chk.ok
            for w in warn:
                self.say("  " + w)
            self.output.setPlainText(text)
            self.say("Posted {} lines of G-code for {} in {} file(s); read-back: {} ({} of {} points, tip {:.4f} mm, "
                     "axis {:.3f} deg)".format(text.count("\n"), Path(mfile).name, len(texts),
                                               "PASS" if same else "FAIL", chk.matched, chk.n, chk.max_tip_err,
                                               chk.max_axis_err))
        elif posts_compat.is_post(dialect):
            # a plug-in post of the robot's controller family; options of its native dialect (base frame, blend)
            info = posts_compat.info(dialect)
            # owner decision 2026-12-06: no plug-in post is verified for machine use; it posts SIMULATION ONLY after a
            # Yes (the preview after Generate asks nothing), else it is refused. Round 9: asked also after a
            # simulation-only answer for missing cell data (the cable), which is another reason
            if not show_only and not self._confirm(
                    "Plug-in post: SIMULATION ONLY", "The plug-in post {} is {}. Post it SIMULATION ONLY (program "
                    "name ..._SIMONLY; a post that cannot carry the mark saves into a folder <program>_SIMONLY with "
                    "SIMULATION_ONLY.txt; for the controller's simulator)? Otherwise choose the robot's own language."
                    .format(dialect, posts_compat.MACHINE_REFUSAL)):
                self.say("Not posted: " + posts_compat.machine_refusal(dialect).replace("not posted ", "", 1))
                self.output.setPlainText("; " + posts_compat.machine_refusal(dialect) + "\n")
                return
            recs = posts_compat.simulation_only(recs, dialect)
            sim_only = True
            self.say("  " + posts_compat.sim_warning(dialect))
            try:
                plug = posts_compat.post_program(recs, dialect,
                                                 **program.post_options(self.station.robot, info.native))
            except Exception as e:     # any exception from a post is a refusal, never a raw error or a file
                self.say("Not posted ({}): {}".format(dialect, e))
                self.output.setPlainText("; not posted: {}\n".format(e))
                return
            if plug.readback.startswith("FAIL"):
                # a failed read-back (a paged program, a changed target) is refused: nothing is offered or written
                self.say("Not posted ({}): the program does not read back equal to the plan: {}".format(
                    dialect, plug.readback))
                self.output.setPlainText("; not posted: {}\n".format(plug.readback.replace("\n", "\n; ")))
                return
            # round 11: the unmarked text of a folder-mode program is never shown; its warning and files are
            text = posts_compat.sim_folder_preview(dialect, plug) if plug.sim_folder else plug.text()
            self.output.setPlainText(text)
            same = plug.readback == "PASS"
            for w in plug.warnings + ["blocked: " + b for b in plug.blocked]:
                self.say("  " + w)
            self.say("Posted {} file(s) with the plug-in post {} ({}); read-back: {}".format(
                len(plug.files), info.file, info.licence,
                plug.readback if info.parser else "none (generated only: check the program on the controller's "
                                                   "simulator before use)"))
        else:
            # lithocam's own writers: write, then read back (program.write_checked); a failed check is not posted.
            # KRL and RAPID carry the tool load: an unknown mass posts a PLACEHOLDER only after a Yes (ruling D10)
            extra = {}
            unknown = program.unknown_payload_tools(recs) if dialect in ("krl", "rapid", "fanuc") else []
            if unknown and (show_only or self._confirm(
                    "Payload unknown", "The mass of tool(s) {} is not known. The {} program needs load data. Post a "
                    "PLACEHOLDER to set on the controller before running? Otherwise enter the spindle mass "
                    "(Station spindle).".format(", ".join(unknown), dialect.upper()))):
                extra["allow_unknown_payload"] = True
            cogs = program.placeholder_cog_tools(recs) if dialect in ("krl", "rapid", "fanuc") else []
            if cogs and (show_only or self._confirm(
                    "Centre of gravity is a placeholder", "The centre of gravity of tool(s) {} is a PLACEHOLDER "
                    "estimate on the tool axis (the spindle has no body sizes or masses). Check it against your "
                    "tool, then post? The program marks it PLACEHOLDER. Otherwise give the spindle a cog or "
                    "per-body masses.".format(", ".join(cogs)))):
                extra["allow_placeholder_cog"] = True
            prof = controller.of_station(self.station)
            if controller.needs_ack(prof, dialect) and (show_only or self._confirm(
                    "Controller limits not verified", controller.ack_message(prof).capitalize() + ". Post anyway?")):
                extra["allow_unverified_controller"] = True
            if dialect in ("krl", "rapid"):        # a split program is saved as a bundle folder (pagebundle)
                extra["bundle_header"] = True
            try:
                done = program.write_checked(self.station, self.robot, recs, dialect,
                                             unreachable_ok=ex.unreachable if allow_ur else 0, **extra)
            except program.PostRefused as e:
                rest = str(e).replace("not posted: ", "", 1)
                # (the controller generation: the Problems tab comes to the front with its Blocked row, whose fix
                # opens the red Controller generation field of the Station page; journeys D4)
                if show_only:                   # the preview of Simulate: what Post will do; no focus, no selection
                    self.say("Post will refuse ({}): {}".format(dialect, rest))
                    self.output.setPlainText("; post will refuse: " + rest.replace("\n", "\n; ") + "\n")
                    return
                self.say("Not posted ({}): {}".format(dialect, rest))
                self.output.setPlainText("; " + str(e).replace("\n", "\n; ") + "\n")
                self._open_refusal_place(e)
                return
            text, files, same = done.text, done.files, True
            self.output.setPlainText(text)
            for w in done.warnings:
                self.say("  " + w)
            self.say("Posted {} lines ({}{}); read-back: {}".format(
                text.count("\n"), dialect, ", {} files".format(len(files)) if len(files) > 1 else "",
                "; ".join(done.readback)))
        if show_only:
            return
        # the alpha banner (owner decision 2026-12-07): in the Log and on the save dialog of every post, as in the
        # program's header block
        self.say(post.ALPHA_BANNER)
        fn, _ = QFileDialog.getSaveFileName(self, ("Save robot program (SIMULATION ONLY)" if sim_only else
                                                   "Save robot program") + " - " + post.ALPHA_BANNER,
                                            prog.name + ("_SIMONLY" if sim_only else "") + post.EXTENSIONS[dialect])
        if not fn:
            self.say("Not posted: no file was chosen. The program is in the Posted program tab; nothing was written.")
            return
        folder_mode = posts_compat.is_post(dialect) and bool(plug.sim_folder)
        if sim_only and not folder_mode and not Path(fn).stem.upper().endswith("_SIMONLY"):
            # round 9: a SIMULATION ONLY program is saved as <stem>_SIMONLY<ext> whatever name is chosen, so it never
            # overwrites a machine program (Main.mod) and its file name keeps the mark
            fn = str(Path(fn).with_name(Path(fn).stem + "_SIMONLY" + Path(fn).suffix))
            self.say("SIMULATION ONLY: saved as {} (the file name carries _SIMONLY)".format(Path(fn).name))
        if fn:
            # every file of the post, all or none, read back before it is moved into place (progwrite): a split
            # program's parts beside the main file, a plug-in post's bytes and its other files
            from . import pagebundle, progwrite
            from .api import _plugin_entries, _program_entries, _sim_marks, _write_sim_folder
            paged = files is not None and len(files) > 1 and dialect in ("krl", "rapid")
            # owner decision 2026-12-06: a post that cannot keep the marks saves into <program>_SIMONLY/ with
            # SIMULATION_ONLY.txt; every other plug-in post keeps the marks in its files, never the folder
            why = _sim_marks(fn, plug) if posts_compat.is_post(dialect) and not folder_mode else ""
            if why:         # round 9: the marks of a SIMULATION ONLY plug-in program, as saved
                self.say("Not posted ({}, SIMULATION ONLY): {}".format(dialect, why))
                self.output.setPlainText("; not posted (SIMULATION ONLY): {}\n".format(why))
                return
            try:
                if paged:   # one folder <name>/ with the wrapper and every page, read back whole from disk
                    self._last_bundle = b = pagebundle.post_bundle(
                        self.station, self.robot, recs, done, dialect, Path(fn).parent / Path(fn).stem, ex.key,
                        {}, ex.unreachable if allow_ur else 0, prog.name)
                    self.say(b.message())
                    fn = str(Path(b.folder) / b.wrapper)
                    saved = [fn]
                elif folder_mode:
                    saved = _write_sim_folder(Path(fn).parent / str(recs[0].data["name"]), plug, recs, dialect,
                                              ex.key, program.post_options(self.station.robot, info.native),
                                              prog.name)
                    fn = str(Path(fn).parent / str(recs[0].data["name"]))
                    self.say("SIMULATION ONLY: the files carry no mark of their own; they are in the folder {} "
                             "beside {}".format(fn, posts_compat.SIM_FILE))
                else:
                    saved = progwrite.write_files(
                        _plugin_entries(fn, plug) if posts_compat.is_post(dialect) else
                        _program_entries(fn, files, dialect) if files is not None and len(files) > 1 else
                        [(fn, text)], prog.name, plugin=dialect if posts_compat.is_post(dialect) else "")
            except program.PostRefused as e:
                self.say("Not posted ({}): {}".format(dialect, str(e).replace("not posted: ", "", 1)))
                self.output.setPlainText("; " + str(e).replace("\n", "\n; ") + "\n")
                return
            for f in saved[1:]:
                self.say("Saved {}".format(f))
            self.say("Saved {}".format(fn))
            if not hasattr(self, "_post_files"):
                self._post_files = {}
            self._post_files[prog.name] = fn              # a later refusal names an older file here
            if sim_only:      # not for the machine: the program is not marked Posted; the cable field stays red
                if not cable_sim:
                    return
                self.say("SIMULATION ONLY: required cell data is not entered (the cable allowance, the turntable E1 "
                         "data or the body clearance; the program header names it). Enter it (Station page), "
                         "generate again, then post for the machine.")
                return
            if same:                                   # "Posted" only after the file is written
                self._posted_key = self.expansion.key
                self._fire(SM.Event.POSTED)
                self._update_checklist()

    def _stock_check(self):
        if self.part is None or self.station.stock is None:
            self.say("Stock check needs a part and a stock")
            return
        tools = self._tools()
        tris, mesh = self.part
        for p in self.station.programs:
            for s in p.steps:
                if s.kind in cam.GENERATORS and s.params.get("tool") in tools:
                    tool = tools[s.params["tool"]]
                    if not lc.has_cutter(tool):
                        continue
                    params = program._gen_params(s.kind, dict(catalog.default_params(s.spec), **s.params))
                    try:
                        moves = cam.GENERATORS[s.kind](tris, mesh, tool, self.station.stock, **params)
                    except Exception as e:   # noqa: BLE001 - e.g. rest machining needs the previous tool
                        self.say("Z-map {} / {}: not checked ({})".format(p.name, s.title(), e))
                        continue
                    stats, _ = cam.zmap_check(tris, mesh, tool, moves, self.station.stock, 1.0)
                    self.say("Z-map {} / {}: leftover max {:.3f} mm, gouge {:.3f} mm over {} cells".format(
                        p.name, s.title(), stats.max_dev, -min(0.0, stats.min_dev), stats.cells))

    # ---------------------------------------------------------------- cut stock (studio.process)
    def _clear_stock(self):
        """Forget the stock run (one in flight is abandoned), its leftover map and the process report."""
        self._fire(SM.Event.STOCK_CLEARED)

    def _do_clear_stock(self):
        """The machine's CLEAR_STOCK: the data and the view. A run in flight is told to stop; its reply carries
        an old number and is dropped."""
        self._stock_gen += 1
        wk, self._stock_worker = self._stock_worker, None
        if wk is not None:
            wk.cancel.set()
        sp, self._stock_progress = self._stock_progress, None
        self.progress_panel.end(sp, "cancel", note="The result it belonged to is gone.")
        self._stock_run = None
        self.process_report = None
        self._stock_shown = None
        if not hasattr(self, "leftover_legend"):
            return                                  # the window is still being built
        self._hide_leftover("No leftover map: the stock run was cleared. Generate, tick Stock, choose a stage.")
        if self.step_feeds:
            self.step_feeds = {}
            self._rebuild_tree()
        self.view.set_stock_mesh(None, None, np.eye(4))
        self.view.show_part(True)
        self.view.show_path(True)

    # ---------------------------------------------------------------- leftover colour map (lithocam.leftovermap)
    def _hide_leftover(self, text: str = ""):
        had = getattr(self, "leftover", None) is not None or bool(getattr(self, "_leftover_rows", []))
        self.leftover, self._leftover_rows = None, []
        self.view._replace("leftover", [])
        if text and hasattr(self, "leftover_legend"):
            self.leftover_legend.setText(text)
        if had and hasattr(self, "bottom_tabs"):
            self._model_issues_changed()

    def leftover_overlay(self):
        """(triangles (m, 3, 3) mm in the part frame, colours (m, 3, 3)) of the leftover map as drawn, or None."""
        lm = self.leftover
        return None if lm is None else (lm.tris, lm.corner_colors())

    def _leftover_changed(self):
        """The Leftover box changed, or a stock run came in: compute the map of the final stock on the part at the
        chosen stage and draw it on the part. Without a stock run: a clear message and no map."""
        stage = self.leftover_box.currentData()
        if not stage:
            self._hide_leftover("Leftover map off.")
            if self.stock_run is not None and self.stock_box.isChecked():
                self._show_stock(self.sim.value(), force=True)
            else:
                self.view.show_part(True)
            return False
        if self.part is None:
            # the map compares the cut stock with the part: without a part there is nothing to compare (the disc
            # examples have a stock and no part; journeys D8 said "no stock run" right after a finished one)
            self._hide_leftover("No leftover map: no part is loaded. The map compares the cut stock with the part; "
                                "load a part (Part on the toolbar).")
            self.say("Leftover map: no part is loaded; the map compares the cut stock with the part")
            return False
        if self.stock_run is None:
            self._hide_leftover("No leftover map: there is no stock run. Generate the program (F5) and tick Stock; "
                                "the map is read from that run.")
            self.say("Leftover map: no stock run exists. Generate the program and tick Stock first"
                     + (" (the stock run is still computing)" if self._stock_busy else ""))
            return False
        ok, why = self.machine.allowed(SM.Action.LEFTOVER_MAP)
        if not ok:                                   # the run belongs to the program before an edit
            self._hide_leftover("No leftover map: " + why)
            self.say("Leftover map: " + why)
            return False
        from .. import leftovermap as LM
        run = self.stock_run
        try:
            # samples every stock cell: the map cannot show anything finer than the grid it is read from
            lm = LM.leftover_map(run.stock, self.part[0], stage, getattr(self, "tolerance_profile", None),
                                 sample_mm=float(run.cell))
        except LM.LeftoverError as e:
            self._hide_leftover("No leftover map: {}".format(e))
            self.say("Leftover map: {}".format(e))
            return False
        self.leftover = lm
        from .view3d import colored_mesh_entity, qmatrix
        tris, cols = self.leftover_overlay()
        ent, tf = colored_mesh_entity(self.view.root, tris * 1e-3, cols)
        tf.setMatrix(qmatrix(self._scene_work()))
        self.view._replace("leftover", [ent])
        self.view.set_stock_mesh(None, None, np.eye(4))      # the cut stock and the plain part would cover the map
        self.view.show_part(False)
        self._stock_shown = None
        s = lm.summary()
        lines = lm.legend()
        html = ["<b>{}</b>".format(lines[0]), lines[1]]
        html += ["<b style='color:{}'>{}</b>".format(theme.c("alert"), t) for t in lines[2:]
                 if t.startswith("NOT A CHECK")]
        for b in lm.bands:
            html.append("<span style='background-color: rgb({},{},{})'>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;</span> "
                        "{:5.1f} % &nbsp; {}".format(*(int(round(255 * c)) for c in b.rgb), 100 * b.share, b.label))
        html.append("largest leftover {} mm{}; deepest gouge {} mm".format(
            s["max_leftover_mm"], " (clamped: at least)" if s["max_leftover_is_clamped"] else "", s["max_gouge_mm"]))
        self.leftover_legend.setText("<br>".join(html))
        self._leftover_rows = [(i["severity"], "{:<9} [{}] {}".format(
            "Error" if i["severity"] == "error" else "Warning", i["code"], i["message"]), None) for i in lm.issues]
        self.say("Leftover map vs {} (T {:g} mm), stock cell {:g} mm: largest leftover {} mm, deepest gouge {} mm"
                 .format(stage, lm.T_mm, lm.cell_mm, s["max_leftover_mm"], s["max_gouge_mm"]))
        for i in lm.issues:
            self.say("  {}: {}".format(i["severity"].upper(), i["message"]))
        self._model_issues_changed()
        return True

    def _toggle_stock(self, on):
        if not on:
            self._after_stock = None
            self._clear_stock()
            return
        if self._expansion is None:
            self.say("Stock: the cut stock is computed after the next simulation")
        elif self.machine.is_in(SM.Stock, SM.Stock.NONE):
            self._start_stock()

    def _start_stock(self) -> bool:
        if self.station.stock is None:
            self.say("Stock: the station has no stock box")
            return False
        out = self._fire(SM.Event.STOCK_STARTED)
        if out.refused:
            self.say("Stock run not started: " + out.refused)
            return False
        import copy
        self._stock_gen += 1
        self.say("Cutting the stock along {} robot samples ...".format(len(self.sim_q)))
        th = QThread(self)
        self._stock_progress = self.progress_panel.begin("Stock simulation", on_cancel=self._cancel_stock)
        wk = StockWorker(self._stock_gen, copy.deepcopy(self.station), program.load_robot(self.station.robot),
                         self._expansion, self._tools(), token=self._stock_progress.token)
        wk.moveToThread(th)
        th.started.connect(wk.run)
        wk.progress.connect(self._progress)      # bound slots: queued into the GUI thread
        wk.event.connect(self.progress_panel.on_event)
        wk.done.connect(self._stock_done)
        wk.done.connect(th.quit)
        self._prune_threads()
        self._threads.append((th, wk))
        self._stock_worker = wk
        th.start()
        return True

    def _cancel_stock(self):
        """Cancel the running stock simulation: it stops before its next cut. Nothing changes on screen."""
        out = self._fire(SM.Event.CANCEL_STOCK)
        if out.refused:
            self.statusBar().showMessage("Cancel: " + out.refused, 6000)
        return not out.refused

    def _stock_done(self, gen, run, err):
        if gen != self._stock_gen:
            return                               # an abandoned run (the result it belonged to is gone)
        self._stock_worker = None
        sp, self._stock_progress = self._stock_progress, None
        keep = "Nothing changed. No cut stock is shown."
        if err == StockWorker.CANCELLED:
            self._fire(SM.Event.STOCK_STOPPED)
            self.progress_panel.end(sp, "cancel", note=keep)
            self.say("Stock simulation cancelled: nothing changed, no cut stock is shown. Untick and tick Stock to "
                     "run it again.")
            self._after_stock = None
        elif err or run is None:
            self._fire(SM.Event.STOCK_FAILED)
            self.progress_panel.end(sp, "fail", note="Nothing changed. The Log tab has the reason.")
            self.say("Stock simulation failed:\n" + (err or "no result"))
            self._after_stock = None
            self._batch_exit_on_error()
        else:
            out = self._fire(SM.Event.STOCK_FINISHED, payload=run)
            if not out.has(SM.Act.INSTALL_STOCK):    # cancelled just before the worker finished: dropped
                self.progress_panel.end(sp, "cancel", note=keep)
                self._after_stock = None
            else:
                self.progress_panel.end(sp, facts=["{:,} cuts".format(len(run.steps)),
                                                   "{:.4g} dm3 removed".format(float(run.total_removed) / 1e6)])
                cb, self._after_stock = self._after_stock, None
                if cb is not None:
                    cb()
        self._prune_threads()

    def _install_stock(self, run):
        """Put a finished stock run on screen (the machine's INSTALL_STOCK)."""
        self._stock_run = run
        dev = str(getattr(run, "device", "cpu"))        # which path cut it (lithocam.gpu.stock), for the log
        self.say("Stock cut on the {} ({}, {:.1f} s)".format(
            "GPU" if dev != "cpu" else "CPU", "float32, " + dev if dev != "cpu" else "float64", run.seconds))
        for m in run.messages:
            self.say("  " + m)
        if self.machine.is_in(SM.Stock, SM.Stock.STALE):
            self.say("The program changed while the stock was cut: this cut stock belongs to the program before "
                     "your edit.")
        self._update_step_feeds()
        self._stock_shown = None
        if self.stock_box.isChecked():
            self._show_stock(self.sim.value(), force=True)
        if self.leftover_box.currentData():
            self._leftover_changed()

    def _update_step_feeds(self, feeds=None):
        """Feed-limit badges in the tree: from a process report, or from the stock run with the sourced constants."""
        self.step_feeds = {}
        prog = getattr(self, "_expanded_prog", None)
        if prog is None or self.stock_run is None or self.expansion is None:
            return
        try:
            if feeds is None:
                from . import process
                feeds = process.step_feed_limits(self.station, self.stock_run, self.expansion, self.robot, self._tools(),
                                                 prog, self._constants_given)
            for idx, sf in feeds.items():
                if idx < len(prog.steps):
                    self.step_feeds[id(prog.steps[idx])] = sf
        except Exception as e:   # noqa: BLE001 - the badges are advisory
            self.say("Feed limits not shown: {}".format(e))
        self._rebuild_tree()

    def _show_stock(self, i, force=False):
        """The latest stock snapshot at or before sample i; stress colours on the final one after a process check."""
        run = self.stock_run
        if run is None or not self.stock_box.isChecked():
            return
        if getattr(self, "leftover", None) is not None:   # the leftover map is on the part: the stock would cover it
            return
        k = run.frame_at(int(i))
        if k == self._stock_shown and not force:
            return
        self._stock_shown = k
        _, V, F = run.frames[k]
        rep = self.process_report
        colors = rep.colors if rep is not None and rep.colors is not None and k == len(run.frames) - 1 else None
        self.view.set_stock_mesh(V, F, self._scene_work(), colors)
        self.view.show_part(False)               # the cut stock is the part being made; the model would z-fight
        self.view.show_path(False)               # and it shows where the tool has been

    def _setup_sheet(self):
        """Save studio.sheet.setup_sheet of the generated program (with removed volumes when the stock run is in)."""
        if self.expansion is None:
            self.say("Setup sheet: generate the program first (F5)")
            return
        self._sync_states()
        ok, why = self.machine.allowed(SM.Action.SETUP_SHEET)
        if not ok:
            self.say("Setup sheet: " + why)
            return
        from . import sheet
        prog = self._expanded_prog
        text = sheet.setup_sheet(self.station, self.expansion, prog, self._tools(), self.stock_run)
        b = getattr(self, "_last_bundle", None)
        if b is not None and self.expansion.key and b.plan_key == self.expansion.key:
            text = text.rstrip("\n") + "\n\n" + b.sheet()     # the posted pages of this plan and their checksums
        fn, _ = QFileDialog.getSaveFileName(self, "Save setup sheet", prog.name + "_setup_sheet.md", "Markdown (*.md)")
        if not fn:
            return
        Path(fn).write_text(text, encoding="utf-8")
        self.say("Setup sheet written to {}{}".format(fn, "" if self.stock_run is not None else
                                                         " (no removed volumes: switch the Stock box on first)"))

    def _process_check(self):
        """Process check: asks for the constants, then runs in a worker. Without a stock run it cuts the stock
        first and goes on when that run is in (the machine's Process region waits for it)."""
        m = self.machine
        self._sync_states()
        ok, why = m.allowed(SM.Action.PROCESS_CHECK)
        if not ok:
            self.say("Process check: " + why)
            return
        if self._stock_run is None:
            if self._fire(SM.Event.PROCESS_WAIT).refused:
                return
            self.say("Process check: cutting the stock first")
            if m.is_in(SM.Stock, SM.Stock.NONE):
                if not self.stock_box.isChecked():
                    self.stock_box.setChecked(True)  # starts the stock run
                else:
                    self._start_stock()
                if not m.is_in(SM.Stock, SM.Stock.RUNNING):       # it could not start (no stock box)
                    self._fire(SM.Event.PROCESS_DECLINED)
            return
        self._process_dialog()

    def _process_dialog(self):
        m = self.machine
        ok, why = m.allowed(SM.Action.PROCESS_START)
        if not ok:
            self.say("Process check: " + why)
            self._fire(SM.Event.PROCESS_DECLINED)
            return
        dlg = ConstantsDialog(self, self.station.material, self.station.robot, self._constants_given)
        if dlg.exec() != QDialog.Accepted:
            self._fire(SM.Event.PROCESS_DECLINED)
            return
        try:
            given = dlg.values()
        except ValueError as e:
            QMessageBox.warning(self, "Process check", str(e))
            self._fire(SM.Event.PROCESS_DECLINED)
            return
        self._constants_given = given
        self._start_process(given)

    def _start_process(self, given):
        import copy
        out = self._fire(SM.Event.PROCESS_STARTED)
        if out.refused:
            self.say("Process check not started: " + out.refused)
            return False
        self.say("Process check ...")
        self._process_run += 1
        th = QThread(self)
        self._process_progress = self.progress_panel.begin("Process check", on_cancel=self._cancel_process)
        wk = ProcessWorker(self._process_run, copy.deepcopy(self.station), program.load_robot(self.station.robot),
                           self._stock_run, self._expansion, self._tools(), given,
                           copy.deepcopy(getattr(self, "_expanded_prog", None)), token=self._process_progress.token)
        wk.moveToThread(th)
        th.started.connect(wk.run)
        wk.progress.connect(self._progress)
        wk.event.connect(self.progress_panel.on_event)
        wk.done.connect(self._process_done)
        wk.done.connect(th.quit)
        self._prune_threads()
        self._threads.append((th, wk))
        self._process_worker = wk
        th.start()
        return True

    def _cancel_process(self):
        """Cancel the process check (or its wait for the stock run). The previous report stays."""
        out = self._fire(SM.Event.CANCEL_PROCESS)
        if out.refused:
            self.statusBar().showMessage("Cancel: " + out.refused, 6000)
        return not out.refused

    def _process_done(self, gen, rep, err):
        if gen != self._process_run:
            return                               # an abandoned check (the stock run changed)
        self._process_worker = None
        pp, self._process_progress = self._process_progress, None
        keep = "Nothing changed. The previous report is still shown." if self.process_report is not None else \
            "Nothing changed. There is no report."
        if err == ProcessWorker.CANCELLED:
            self._fire(SM.Event.PROCESS_STOPPED)
            self.progress_panel.end(pp, "cancel", note=keep)
            self.say("Process check cancelled: nothing changed (the previous report stays)")
            self._after_process = None
        elif err or rep is None:
            self._fire(SM.Event.PROCESS_FAILED)
            self.progress_panel.end(pp, "fail", note="Nothing changed. The Log tab has the reason.")
            self.say("Process check failed:\n" + (err or "no result"))
            self._after_process = None
            self._batch_exit_on_error()
        else:
            out = self._fire(SM.Event.PROCESS_FINISHED, payload=rep)
            if not out.has(SM.Act.INSTALL_PROCESS):
                self.progress_panel.end(pp, "cancel", note=keep)
                self._after_process = None
            else:
                self.progress_panel.end(pp, facts=["{} steps checked".format(len(rep.steps)),
                                                   "the Process tab has the report"])
                cb, self._after_process = self._after_process, None
                if cb is not None:
                    cb()
        self._prune_threads()

    def _install_process(self, rep):
        """Put a process report on screen (the machine's INSTALL_PROCESS)."""
        self.process_report = rep
        if rep.feed_limits:
            self._update_step_feeds(rep.feed_limits)
        text = rep.text()
        self.say(text)
        self.process_text.setPlainText(text)
        self.show_tab(self.process_text)
        if rep.colors is not None:
            self.say("Stress colours are on the final stock: the bar is at the end")
            self.sim.setValue(self.sim.maximum())
            self._stock_shown = None
            self._show_stock(self.sim.value(), force=True)

    def _record_after_stock(self):
        """--record with --stock: optionally run the process check (--process), then record the frames."""
        if getattr(self, "record_process", None) is not None:
            self._after_process = lambda: QTimer.singleShot(800, self._record_frames)
            self._start_process(self.record_process)
        else:
            QTimer.singleShot(800, self._record_frames)

    def _batch_exit_on_error(self):
        if getattr(self, "record", None):
            Path(self.record[0]).mkdir(parents=True, exist_ok=True)
            Path(self.record[0], "log.txt").write_text(self.log.toPlainText())
            QApplication.exit(3)

    # ---------------------------------------------------------------- files
    def _new(self):
        if not self._discard_ok("Make a new station"):
            return
        self._gen_failed = None
        self.station = program.Station(robot=self.station.robot)
        self._saved_json = self.station.to_json()
        self.part = self.part_tris = None
        self._fire(SM.Event.STATION_REPLACED)       # the plan, the stock run and a Generate in flight go
        self.view.set_path(None, None)
        self.view.set_pieces([], self.station.work_frame())
        self.modeller.load_station()
        self._refresh_scene()
        self._rebuild_tree()
        self.station_changed.emit()

    def _open(self):
        fn, _ = QFileDialog.getOpenFileName(self, "Open station", "", "lithocam station (*.lcs.json *.json)")
        if fn:
            self.open_station(fn)

    def open_station(self, fn):
        if not self._discard_ok("Open {}".format(Path(str(fn)).name)):
            return
        try:
            st = program.Station.load(fn)
            self._gen_failed = None
            self.station = st
            self._fire(SM.Event.STATION_REPLACED)   # the plan, the stock run and a Generate in flight go
            if st.tool_library:
                self.tool_lib = list(lc.read_tool_library(st.tool_library).tools)
                self._tools_changed()
            else:                                  # "" = the built-in tools, never the station shown before
                self._load_builtin_tools()
            self.part_tris, self.part = None, None
            if st.part_path and Path(st.part_path).exists():
                # read in this thread: the panel is painted once before it, so the screen says what is happening
                self._open_progress = self.progress_panel.begin("Open station", keep_summary=False)
                self._open_progress.handle(PE.ProgressEvent("stage", stage="read"))
                self.progress_panel.refresh(force=True)
                if self.isVisible():
                    from PySide6.QtCore import QEventLoop
                    QApplication.processEvents(QEventLoop.ExcludeUserInputEvents)
                try:
                    tris = cam.load_part(st.part_path)          # STL or height-field .npz
                    self.part_tris, self.part = tris, (tris, cam.trimesh(tris))
                finally:
                    self.progress_panel.end(self._open_progress)
                    self._open_progress = None
                if st.stock is None:
                    st.stock = cam.stock_box(tris, 0.0)
            self._yaw = 0.0
            self.view.set_path(None, None)
            self.view.set_pieces([], st.work_frame())
            self.table_box.blockSignals(True)
            self.table_box.setChecked(st.turntable is not None)
            self.table_box.blockSignals(False)
            self._set_robot(st.robot, first=True)
            self._view("iso")
            self._station_path = str(fn)           # saved results go beside it
            self.modeller.load_station()           # a model stack is evaluated in a worker; selections resolve
            self.say("Opened {}".format(fn))
            self._mark_saved()
            self.station_changed.emit()
        except Exception as e:   # noqa: BLE001
            if getattr(self, "batch", False):               # no dialog in batch modes: log it and exit
                self.say("Open {} failed: {}".format(fn, e))
                print("Open {} failed: {}".format(fn, e), file=sys.stderr)
                QTimer.singleShot(0, lambda: QApplication.exit(3))
                return
            QMessageBox.warning(self, "Open", str(e))

    def _save(self):
        fn, _ = QFileDialog.getSaveFileName(self, "Save station", "station.lcs.json", "lithocam station (*.json)")
        if fn:
            note = self._save_part_beside(fn)
            Path(fn).write_text(self.station.to_json())
            self._station_path = fn
            self._mark_saved()
            self.say("Saved {}{}".format(fn, note))

    def _save_part_beside(self, fn) -> str:
        """A part that lives only in memory (the built-in dome: no part file, no model stack) is written as an STL
        beside the station file and the station points to it, so reopening it brings the part back (UI journeys D7,
        2026-12-05). Returns the words for the Saved line. When it cannot be written, the station is saved without
        it and a dialog says so and why."""
        st = self.station
        if self.part_tris is None or st.part_path or st.part_model:
            return ""
        name = Path(str(fn)).name
        stem = name[:-len(".lcs.json")] if name.endswith(".lcs.json") else Path(name).stem
        part_fn = Path(str(fn)).with_name(stem + ".part.stl")
        try:
            from ..printing.geom import write_stl
            write_stl(part_fn, self.part_tris)
        except Exception as e:   # noqa: BLE001
            msg = ("The part could not be written beside the station ({}): {}. The station file is saved without a "
                   "part; reopened, it has no part. Load the part again (Part) before you save.".format(part_fn, e))
            self.say("Part not saved: " + msg)
            QMessageBox.warning(self, "Part not saved", msg)
            return " (without its part: see the message)"
        st.part_path = str(part_fn)
        return "; the part (it had no file) is saved beside it as {}".format(part_fn.name)

    # ---------------------------------------------------------------- saved results and replay (studio.result)
    def _show_loaded(self, ex, run=None, prog=None, sig=None):
        """Show a plan that was not generated here (a saved result or a replayed program) on the simulation bar,
        with its stock run when it has one. `sig`: what it was made from (livestock), None for replay only."""
        # a Generate still running is cancelled and its plan dropped (the machine's Generate region)
        self._fire(SM.Event.RESULT_LOADED if getattr(ex, "key", "") else SM.Event.REPLAY_LOADED,
                   payload=(ex, prog or self._current_program(), sig, run))

    def _save_result(self):
        from . import result
        ex = self.expansion
        if ex is None or getattr(ex, "origin", ""):
            self.say("Save result: generate the program first (a loaded or replayed plan is saved already)")
            return
        self._sync_states()
        ok, why = self.machine.allowed(SM.Action.SAVE_RESULT)
        if not ok:
            self.say("Save result: " + why)
            return
        prog = getattr(self, "_expanded_prog", None) or self._current_program()
        if self._stock_busy:
            self.say("Save result: the stock run is still being computed; the result is saved without it")
        start = result.default_path(getattr(self, "_station_path", "") or "station.lcs.json", prog.name)
        fn, _ = QFileDialog.getSaveFileName(self, "Save result", str(start), "lithocam result (*.lcr.npz)")
        if not fn:
            return
        try:
            result.save(fn, self.station, prog, ex, self.stock_run, getattr(self, "_exp_sig", None))
        except (OSError, ValueError, TypeError) as e:
            QMessageBox.warning(self, "Save result", str(e))
            return
        self.say("Result saved to {} ({} samples{})".format(fn, len(ex.joints()),
                                                              ", with the stock run" if self.stock_run else ""))

    def _open_result(self):
        from . import result
        start = str(Path(getattr(self, "_station_path", "") or ".").parent)
        fn, _ = QFileDialog.getOpenFileName(self, "Open result", start, "lithocam result (*.lcr.npz)")
        if not fn:
            return
        try:
            res = result.open_result(fn, self.station)
        except result.StaleResult as e:
            ans = QMessageBox.question(self, "Open result", "{}\n\nReplay it anyway? It is marked stale and is not "
                                       "posted.".format(e))
            if ans != QMessageBox.Yes:
                return
            res = result.open_result(fn, self.station, allow_stale=True)
        except (OSError, ValueError, KeyError) as e:
            QMessageBox.warning(self, "Open result", str(e))
            return
        prog = next((p for p in self.station.programs if p.name == res.program_name), None)
        self.say("Opened result {}{}".format(fn, " (STALE: {})".format("; ".join(res.reasons)) if res.stale else ""))
        self._show_loaded(res.expansion, res.stock_run, prog, None if res.stale else res.signature)

    def _replay_posted(self):
        from . import replay
        fn, _ = QFileDialog.getOpenFileName(self, "Replay a posted program", "",
                                            "Robot programs (*.mod *.modx *.prg *.src *.script *.urscript);;"
                                            "All files (*)")
        if not fn:
            return
        try:
            ex = replay.load_program(fn, self.station, program.load_robot(self.station.robot))
        except (OSError, ValueError) as e:
            QMessageBox.warning(self, "Replay", str(e))
            return
        self.say("Replaying {} on the {}".format(fn, program.ROBOTS[self.station.robot][0]))
        self._show_loaded(ex)


_ORPHANS: List[tuple] = []     # worker threads that had not stopped when their window closed (kept, not destroyed)
ORPHAN_EXIT_WAIT_S = 600.0     # at exit, the wait for parked threads (a native cell build on a slow CPU, minutes)
_EXIT_HOOK = []                # the atexit drain, registered once, on the first park


def _park(th, wk) -> None:
    """A worker thread that had not stopped by its window's close wait: told to stop (its cancel token and quit),
    unparented so the window's teardown cannot destroy it running, and kept in _ORPHANS until it finishes. The
    process waits for it before Python and Qt tear down (_drain_orphans_at_exit): Qt aborts the process when a
    QThread is destroyed while running."""
    import atexit
    if hasattr(wk, "cancel"):
        wk.cancel.set()
    th.quit()
    th.setParent(None)
    _ORPHANS.append((th, wk))
    if not _EXIT_HOOK:            # registered after QtCore and the QApplication: runs before their exit hooks
        atexit.register(_drain_orphans_at_exit)
        _EXIT_HOOK.append(True)


def drain_orphans(timeout: float, report_every: float = 10.0) -> List[str]:
    """Wait up to `timeout` s for the parked worker threads; the finished ones are dropped. Returns the names of
    those still running. Names the running ones on stderr every `report_every` s while it waits."""
    import time
    t0 = time.monotonic()
    said = None
    while True:
        _ORPHANS[:] = [(th, wk) for th, wk in _ORPHANS if not th.wait(0)]
        left = [type(wk).__name__ for _, wk in _ORPHANS]
        now = time.monotonic()
        if not left or now - t0 >= timeout:
            return left
        if said is None or now - said >= report_every:
            print("lithocam studio: waiting for worker thread(s) to stop: {} ({:.0f} s of at most {:.0f} s)".format(
                ", ".join(left), now - t0, timeout), file=sys.stderr, flush=True)
            said = now
        _ORPHANS[0][0].wait(int(max(1, min(200, (t0 + timeout - now) * 1000))))


def _drain_orphans_at_exit() -> None:
    """atexit: wait for the parked threads. One still running after ORPHAN_EXIT_WAIT_S is named and the process
    ends at once (exit code 70) instead of letting Qt destroy a running QThread (abort, exit 134)."""
    if not _ORPHANS:
        return
    left = drain_orphans(ORPHAN_EXIT_WAIT_S)
    if left:
        import os
        print("lithocam studio: {} still running {:.0f} s after exit was asked; the process ends without destroying "
              "them (exit code 70)".format(", ".join(left), ORPHAN_EXIT_WAIT_S), file=sys.stderr, flush=True)
        sys.stdout.flush()
        os._exit(70)


# examples kept on disk but not offered in the Examples menu of this release: stem -> why
PULLED_EXAMPLES = {
    "disc_saw_kr120": "pulled from 0.1.0a3; a4: needs a saw-planner unwind between profile edges or measured cable data "
                      "(the profile cut turns axis 4 + axis 6 to 296 deg, outside the placeholder wrist window)",
}


def _examples_dir() -> Path:
    """examples/studio of the repo, or of the bundle in a frozen executable."""
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent)) / "examples" / "studio"
    return program.CELLS.parent / "examples" / "studio"


def main(argv=None, splash=None) -> int:
    """Options: --robot ur10e|kr120|kr480_r3330_mt|kr500_r2830_mt|irb6700; --smoke OUT.png [FRACTION]: simulate the demo, capture, exit (CI and docs);
    --record DIR N [--five-axis-demo] [--no-collisions] [--stock] [--process [--constants k=v,...]] [--timeout S]:
    N frames of the simulation (with --stock the cut stock, with --process stress colours on the final stock)."""
    import faulthandler
    if sys.stderr is not None:
        faulthandler.enable()
    argv = list(argv if argv is not None else sys.argv)
    offscreen_guard()
    app = QApplication.instance() or QApplication(argv)   # the launcher's splash made it already
    app.setApplicationName("lithocam studio")
    app.setStyle("Fusion")
    if splash is None:                # started without the launcher: the splash from here on (None in batch modes)
        from .progress_ui import start_splash
        splash = start_splash(argv)
    w = Studio(status=splash.status if splash is not None else None)
    if "--robot" in argv:
        w._set_robot(argv[argv.index("--robot") + 1])
        w._demo()
    stations = [a for a in argv[1:] if a.endswith(".json")]
    w.batch = any(f in argv for f in ("--record", "--smoke", "--teach-smoke", "--teach-record"))
    w.remember_layout = not w.batch and "--idle-exit" not in argv and \
        __import__("os").environ.get("QT_QPA_PLATFORM", "") != "offscreen"   # dock sizes are kept between sessions
    import os as _os
    w.ask_before_discard = not w.batch and "--idle-exit" not in argv and \
        _os.environ.get("QT_QPA_PLATFORM", "") != "offscreen"       # unsaved changes: ask before they are lost
    w.progress_panel.quiet = w.batch      # recorded frames and smoke captures stay as they were: no panel
    w.restore_colour_mode()               # System, Light or Dark as the user left it (System follows Windows)
    if stations:
        if splash is not None:
            splash.status("Opening {} ...".format(Path(stations[0]).name))
        w.open_station(stations[0])
    w.show()
    w.showMaximized()
    if splash is not None:
        splash.finish()
    if "--record" in argv:
        k = argv.index("--record")
        n = int(argv[k + 2]) if len(argv) > k + 2 and argv[k + 2].isdigit() else 60
        w.record = (argv[k + 1], n)
        if "--five-axis-demo" in argv:
            w._demo_five_axis()
        if "--no-collisions" in argv:
            w.collisions.setChecked(False)
        if "--stock" in argv or "--process" in argv:     # show the stock being cut
            w.stock_box.setChecked(True)
        if "--process" in argv:
            # constants: sourced rows for the station material and robot, plus any given as
            # --constants key=value,key=value (a key given as key= refuses its sourced row)
            given = {}
            if "--constants" in argv:
                for kv in argv[argv.index("--constants") + 1].split(","):
                    if "=" in kv:
                        k_, v_ = kv.split("=", 1)
                        given[k_.strip()] = float(v_) if v_.strip() else None
            w.record_process = given
        limit =int(argv[argv.index("--timeout") + 1]) if "--timeout" in argv else 900
        QTimer.singleShot(limit * 1000, lambda: (Path(w.record[0]).mkdir(parents=True, exist_ok=True),
                                                 Path(w.record[0], "log.txt").write_text(
                                                     w.log.toPlainText() + "\nTIMEOUT"), QApplication.exit(4)))
        # Backstop: a long native call holds the interpreter lock and the Qt timer above cannot run. faulthandler's
        # watchdog runs without it; it writes every thread's stack to DIR/timeout_stack.txt and exits.
        Path(w.record[0]).mkdir(parents=True, exist_ok=True)
        w._watchdog_file = open(Path(w.record[0], "timeout_stack.txt"), "w")
        faulthandler.dump_traceback_later(limit + 60, exit=True, file=w._watchdog_file)
        QTimer.singleShot(1500, w._simulate)
    elif "--teach-record" in argv:
        out = argv[argv.index("--teach-record") + 1]
        w.record = (out, 0)                               # for _batch_exit_on_error
        QTimer.singleShot(240 * 1000, lambda: QApplication.exit(4))
        QTimer.singleShot(1500, lambda: w._teach_record(out))
    elif "--teach-smoke" in argv:
        out = argv[argv.index("--teach-smoke") + 1]
        QTimer.singleShot(1500, lambda: w._teach_smoke(out))
    elif "--idle-exit" in argv:                           # start, idle for S seconds, exit 0 (CI: the window lives)
        # close first: closeEvent stops the worker threads (a QThread destroyed while running aborts the process)
        QTimer.singleShot(int(float(argv[argv.index("--idle-exit") + 1]) * 1000),
                          lambda: (w.close(), QApplication.exit(0)))
    elif "--smoke" in argv:
        k = argv.index("--smoke")
        frac = float(argv[k + 2]) if len(argv) > k + 2 and not argv[k + 2].startswith("--") else 0.6
        w.smoke = (argv[k + 1], frac)
        QTimer.singleShot(1500, w._simulate)
    return app.exec()
