# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Robots menu of the studio: the robot library browser (lithocam.robotlib).

Search the library by text, maker, controller dialect, payload and reach; each row shows the kinematic family, the
download size and the source licence. "Fetch" downloads the robot's URDF and meshes from their original repository
into the user cache (checked by size and git SHA-1); robots whose licence is marked "check licence" ask first.
"Use in station" fetches if needed, registers the robot with the studio (program.ROBOTS, HOME) and selects it.
The studio's jog panel has six joint sliders, so only 6-axis arms are offered for the station; 7-axis arms can be
fetched and used through the API (lithocam.robotlib.load_robot, cell).
"""
from __future__ import annotations

import threading

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (QAbstractItemView, QComboBox, QDialog, QDoubleSpinBox, QHBoxLayout, QLabel, QLineEdit,
                               QMenu, QMessageBox, QPushButton, QTableWidget, QTableWidgetItem, QToolButton,
                               QVBoxLayout)

from .. import robotlib
from . import theme

COLUMNS = ["Robot", "Maker", "Axes", "IK", "Payload kg", "Reach m", "Controller", "Licence", "Size MB", "Fetched"]


class RobotLibraryDialog(QDialog):
    def __init__(self, studio=None, parent=None):
        super().__init__(parent)
        self.st = studio
        self.setWindowTitle("Robot library")
        self.resize(1100, 520)
        v = QVBoxLayout(self)
        f = QHBoxLayout()
        self.text = QLineEdit()
        self.text.setPlaceholderText("Search name or maker")
        self.maker = QComboBox()
        self.maker.addItem("All makers", "")
        for m in robotlib.makers():
            self.maker.addItem(m, m)
        self.dialect = QComboBox()
        self.dialect.addItem("All controllers", "")
        posts = sorted({p for d in robotlib.all_descriptors().values() for p in d["controller"]["posts"]})
        for p in posts:
            self.dialect.addItem(p, p)
        self.payload = QDoubleSpinBox()
        self.payload.setRange(0, 1000)
        self.payload.setSuffix(" kg min")
        self.reach = QDoubleSpinBox()
        self.reach.setRange(0, 5)
        self.reach.setSingleStep(0.1)
        self.reach.setSuffix(" m min")
        for w in (self.text, self.maker, self.dialect, self.payload, self.reach):
            f.addWidget(w)
        v.addLayout(f)
        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.horizontalHeader().setStretchLastSection(True)
        v.addWidget(self.table, 1)
        self.info = QLabel("")
        self.info.setWordWrap(True)
        self.info.setTextInteractionFlags(Qt.TextSelectableByMouse)
        v.addWidget(self.info)
        b = QHBoxLayout()
        self.btn_fetch = QPushButton("Fetch")
        self.btn_use = QPushButton("Use in station")
        close = QPushButton("Close")
        b.addStretch(1)
        for w in (self.btn_fetch, self.btn_use, close):
            b.addWidget(w)
        v.addLayout(b)
        self.text.textChanged.connect(self.refresh)
        for w in (self.maker, self.dialect):
            w.currentIndexChanged.connect(self.refresh)
        for w in (self.payload, self.reach):
            w.valueChanged.connect(self.refresh)
        self.table.itemSelectionChanged.connect(self._selected)
        self.btn_fetch.clicked.connect(lambda: self.fetch(self.current()))
        self.btn_use.clicked.connect(lambda: self.use(self.current()))
        close.clicked.connect(self.accept)
        self._job = None
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._poll)
        self.refresh()

    # ---------------------------------------------------------------- list
    def rows(self):
        return robotlib.search(self.text.text(), self.maker.currentData() or "", self.dialect.currentData() or "",
                               self.payload.value(), self.reach.value())

    def refresh(self, *_):
        rows = self.rows()
        self.table.setRowCount(len(rows))
        for r, d in enumerate(rows):
            vals = [d["name"], d["maker"], str(d["dof"]), d["kinematics"]["family"],
                    "" if d.get("payload_kg") is None else "{:g}".format(d["payload_kg"]), "{:.2f}".format(d["reach_m"]),
                    d["controller"].get("default_post", ""), "{} ({})".format(d["licence"]["spdx"],
                                                                             d["licence"]["status"]),
                    "{:.1f}".format(d["source"]["bytes"] / 1e6), "yes" if robotlib.is_fetched(d["id"]) else ""]
            for c, s in enumerate(vals):
                it = QTableWidgetItem(s)
                it.setData(Qt.UserRole, d["id"])
                self.table.setItem(r, c, it)
        self.table.resizeColumnsToContents()
        self._selected()

    def current(self):
        it = self.table.item(self.table.currentRow(), 0) if self.table.currentRow() >= 0 else None
        return it.data(Qt.UserRole) if it else None

    def _selected(self):
        rid = self.current()
        self.btn_fetch.setEnabled(bool(rid) and self._job is None)
        self.btn_use.setEnabled(bool(rid) and self._job is None and self.st is not None)
        if not rid:
            self.info.setText("{} robots".format(self.table.rowCount()))
            return
        d = robotlib.get(rid)
        lic = d["licence"]
        self.info.setText(
            "{}: {} files, {:.1f} MB from {} @ {} ({}).  Licence {} ({}); {}{}.  IK: {}.  Posts: {}.".format(
                d["name"], len(d["source"]["files"]), d["source"]["bytes"] / 1e6, d["source"]["repo"],
                d["source"]["commit"][:10], d["source"]["urdf_origin"], lic["spdx"], lic["status"],
                lic["licence_file"], ("; " + lic["note"]) if lic.get("note") else "", d["kinematics"]["ik"],
                ", ".join(d["controller"]["posts"])))

    # ---------------------------------------------------------------- actions
    def _confirm(self, d) -> bool:
        lic = d["licence"]
        msg = "Download {} ({:.1f} MB, {} files) from\n{}\n\nLicence: {} ({}).".format(
            d["name"], d["source"]["bytes"] / 1e6, len(d["source"]["files"]), d["source"]["repo"], lic["spdx"],
            lic["status"])
        if lic["status"] != "permissive":
            msg += "\n\nThe licence of this model is not clearly permissive. Fetch only if you have checked it."
        return QMessageBox.question(self, "Fetch robot", msg) == QMessageBox.Yes

    def fetch(self, rid, then=None):
        if not rid or self._job is not None:
            return
        d = robotlib.get(rid)
        if robotlib.is_fetched(rid):
            if then:
                then(rid)
            return
        if not self._confirm(d):
            return
        state = {"done": 0, "total": d["source"]["bytes"], "error": None, "finished": False}

        def work():
            try:
                robotlib.fetch(rid, progress=lambda a, b: state.update(done=a, total=b),
                               allow_unclear=d["licence"]["status"] != "permissive")
            except Exception as e:  # noqa: BLE001  (network, checksum, licence: shown to the user)
                state["error"] = str(e)
            state["finished"] = True
        self._job = (rid, state, then)
        threading.Thread(target=work, daemon=True).start()
        self._timer.start(200)
        self._selected()

    def _poll(self):
        rid, state, then = self._job
        self.info.setText("Fetching {}: {:.1f} of {:.1f} MB".format(rid, state["done"] / 1e6, state["total"] / 1e6))
        if not state["finished"]:
            return
        self._timer.stop()
        self._job = None
        if state["error"]:
            QMessageBox.warning(self, "Fetch failed", state["error"])
        self.refresh()
        if not state["error"] and then:
            then(rid)

    def use(self, rid):
        if not rid or self.st is None:
            return
        d = robotlib.get(rid)
        if d["dof"] != 6:
            QMessageBox.information(self, "Robot library", "{} has {} axes; the studio's station takes 6-axis arms. "
                                    "Use it through lithocam.robotlib.load_robot / cell.".format(d["name"], d["dof"]))
            return
        self.fetch(rid, then=self._use_fetched)

    def _use_fetched(self, rid):
        name = robotlib.register(rid)
        combo = self.st.robot_panel.combo
        if combo.findData(name) < 0:
            combo.addItem(robotlib.get(rid)["name"], name)
        self.st._set_robot(name)
        self.st.say("Robot library: {} in the station ({}).".format(robotlib.get(rid)["name"],
                                                                    robotlib.urdf_path(rid)))


class LibraryTools:
    """The Robots toolbar menu."""

    def __init__(self, studio, toolbar):
        self.st = studio
        b = QToolButton()
        b.setText("Robots")
        b.setToolTip("Robot library: search, fetch and use open robot models (URDF with collision meshes)")
        b.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
        b.setPopupMode(QToolButton.InstantPopup)
        from .app import glyph_icon
        b.setIcon(glyph_icon("Rb", theme.c("badge_robots"), 22))
        m = QMenu(b)
        m.addAction("Robot library ...", self.open)
        b.setMenu(m)
        toolbar.addWidget(b)

    def open(self):
        RobotLibraryDialog(self.st, self.st).exec()
