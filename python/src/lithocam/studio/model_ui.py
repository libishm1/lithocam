# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Studio panels for the model stack and the selection tool (docs/MODEL_STACK.md, docs/SELECTION.md).

ModelPanel: the stack as a list (source, then modifiers) with add, remove, reorder and enable; the parameters of the
chosen row are edited in the studio's Properties panel. Every change re-evaluates the stack in a worker thread
(ModelWorker); the window stays live, the step being evaluated is shown, Cancel stops at the next step.

SelectPanel: detect edges and face groups (worker thread), pick them in the 3D view (click, shift-click to add,
double click to grow), filter by kind and by the operation that will use them, save the picks under a name. A saved
selection is resolved again whenever the part changes; one that does not resolve is shown as an error and blocks
Generate for the steps that use it. For such a selection the panel shows the nearest candidate per lost item,
highlighted in the view, with "Use this" and "Pick again": nothing is applied until the user clicks, and two equally
near candidates must be chosen between first. The detector "scan contours" (lithocam.scancontour) gives sections of
a scan on a plane or a family of planes as chains; its cell and coverage radius have no default.

ModelController owns both panels and the workers; studio.app.Studio holds one (`studio.modeller`).
"""
from __future__ import annotations

import copy
import json
import math
import threading
import traceback
from typing import Dict, List, Optional

import numpy as np
from PySide6.QtCore import QEvent, QObject, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (QCheckBox, QComboBox, QGridLayout, QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem,
                               QMenu, QPlainTextEdit, QProgressBar, QPushButton, QToolButton, QVBoxLayout, QWidget)

from .. import edgeselect as SEL
from .. import modelstack as MS
from . import theme
from . import catalog, model_api

KIND_TOKEN = {k: "edge_" + k for k in ("convex", "concave", "boundary", "silhouette", "ridge", "valley", "tangent",
                                         "section")}        # the overlay colour of each kind (studio.theme)
PICK_COLOUR = theme.rgb("pick")
HOVER_COLOUR = theme.rgb("pick_hover")
CAND_COLOUR = theme.rgb("pick_candidate")    # the candidate offered for a lost item of an unresolved selection
LOST_COLOUR = theme.rgb("pick_lost")         # where the lost item was (start, mid, end of its record)
DIM = 0.55                                  # chains that the current filter does not offer are drawn darker
PICK_PX = 6.0                               # pick radius on screen, px (docs/SELECTION.md: to be tuned by eye)
EDGE_KINDS = ("convex", "concave", "boundary", "ridge", "valley", "section")
RULED_KINDS = ("wire_ruled", "disc_ruled")


class ModelItem:
    """A source or modifier of the stack, shaped like a program step so Properties can edit it."""

    def __init__(self, entry: Dict[str, object], role: str):
        self.entry, self.role, self.kind = entry, role, str(entry["kind"])
        t = MS.TOOLS[self.kind]
        self.spec = catalog.StepSpec(t.id, t.label, "Model", t.glyph or t.id[:2], "done", "", t.params,
                                     "Kernel: {}. Face and edge identity: {}".format(t.kernel, t.identity))

    @property
    def params(self) -> Dict[str, object]:
        return self.entry["params"]

    @property
    def label(self) -> str:
        return str(self.entry.get("label", ""))

    @label.setter
    def label(self, v: str):
        self.entry["label"] = str(v)

    def title(self) -> str:
        return self.label or self.spec.label


# ---------------------------------------------------------------- workers
class ModelWorker(QObject):
    """Evaluates a model stack off the GUI thread: done(gen, ModelResult, (tris, TriMesh), error text)."""
    done = Signal(int, object, object, object)
    progress = Signal(str)
    event = Signal(object)                 # progress_events.ProgressEvent, for the progress panel (studio.progress_ui)
    CANCELLED = "cancelled"

    def __init__(self, evaluator: MS.Evaluator, model: Dict[str, object], gen: int, token: str = ""):
        super().__init__()
        self.evaluator, self.model, self.gen = evaluator, copy.deepcopy(model), gen
        self.token = token
        self.cancel = threading.Event()

    def run(self):
        try:
            from . import progress_events as PE
            rep = PE.Reporter(self.event.emit, self.token, legacy=lambda i, n, t: self.progress.emit(
                "Model {}/{}: {} ...".format(i + 1, n, t)))
            res = self.evaluator.evaluate(self.model, rep, self.cancel)
            if self.cancel.is_set():
                raise MS.Cancelled()
            from . import cam
            tris = res.tris
            self.progress.emit("Model: building the part mesh ({} triangles) ...".format(len(tris)))
            rep.stage("mesh")
            self.done.emit(self.gen, res, (tris, cam.trimesh(tris)), None)
        except MS.Cancelled:
            self.done.emit(self.gen, None, None, self.CANCELLED)
        except MS.ModelError as e:
            self.done.emit(self.gen, None, None, str(e))
        except Exception:   # noqa: BLE001
            self.done.emit(self.gen, None, None, traceback.format_exc())


class DetectWorker(QObject):
    """Runs the detections (edgedetect, meshsegment) for a list of parameter sets off the GUI thread:
    done(gen, {key: EdgeSet}, error text)."""
    done = Signal(int, object, object)
    progress = Signal(str)
    event = Signal(object)                 # progress_events.ProgressEvent, for the progress panel
    token = ""

    def __init__(self, V, F, jobs: List[Dict[str, object]], gen: int, contour=None):
        super().__init__()
        self.V, self.F, self.jobs, self.gen = V, F, copy.deepcopy(jobs), gen
        self.contour = contour             # callable(contour params, (V, F)) -> EdgeSet (studio.model_api.contour_es)
        self.cancel = threading.Event()    # set when the window closes: stops before the next detection, no answer

    def run(self):
        out, errs = {}, []
        for k, p in enumerate(self.jobs):
            if self.cancel.is_set():
                return

            key = json.dumps(p, sort_keys=True, default=str)
            try:
                self.progress.emit("Detecting {} ({}/{}) ...".format(
                    "scan contours" if "contour" in p else p.get("segment", "edges"), k + 1, len(self.jobs)))
                from . import progress_events as PE
                self.event.emit(PE.ProgressEvent("step", self.token, k, len(self.jobs), "Detecting {}".format(
                    "scan contours" if "contour" in p else p.get("segment", "edges"))))
                q = dict(p)
                if "contour" in q:
                    if self.contour is None:
                        raise ValueError("no scan contour detector was given to the worker")
                    out[key] = self.contour(q["contour"], (self.V, self.F))
                elif "segment" in q:
                    from .. import meshsegment
                    out[key] = meshsegment.segment(self.V, self.F, method=q.pop("segment"), **q).es
                else:
                    from .. import edgedetect as ED
                    if "axis" in q:
                        q["axis"] = tuple(q["axis"])
                    out[key] = ED.detect(self.V, self.F, **q)
            except Exception as e:   # noqa: BLE001 - reported; a selection on these parameters then fails to resolve
                errs.append("{}: {}".format("scan contours" if "contour" in p else p.get("segment", "edges"), e))
        self.done.emit(self.gen, out, "; ".join(errs) or None)


# ---------------------------------------------------------------- panels
class ModelPanel(QWidget):
    changed = Signal()                 # the stack was edited (add, remove, reorder, enable, new source)
    picked = Signal(object)            # ModelItem of the chosen row (None when the stack is empty)
    cancel = Signal()
    evaluate = Signal()

    def __init__(self):
        super().__init__()
        self.model: Optional[Dict[str, object]] = None
        v = QVBoxLayout(self)
        v.setContentsMargins(4, 4, 4, 4)
        row = QHBoxLayout()
        self.source = QComboBox()
        for t in MS.TOOLS.values():
            if t.role == "source":
                self.source.addItem(t.label, t.id)
        self.btn_new = QPushButton("New stack")
        self.btn_new.setToolTip("Start a model stack from this source (replaces the part)")
        self.btn_new.clicked.connect(lambda: self.new_stack(self.source.currentData()))
        row.addWidget(self.source, 1)
        row.addWidget(self.btn_new)
        v.addLayout(row)
        self.list = QListWidget()
        self.list.setToolTip("The part is the source with the ticked modifiers applied from top to bottom")
        self.list.currentRowChanged.connect(lambda *_: self.picked.emit(self.current_item()))
        self.list.itemChanged.connect(self._toggled)
        v.addWidget(self.list, 1)
        row = QHBoxLayout()
        self.btn_add = QToolButton()
        self.btn_add.setText("Add modifier")
        self.btn_add.setPopupMode(QToolButton.InstantPopup)
        menu = QMenu(self.btn_add)
        for kernel, title in (("mesh", "Mesh (exact planes)"), ("field", "Field (at a cell size)"),
                              ("scan", "Scan")):
            sub = menu.addMenu(title)
            for t in MS.TOOLS.values():
                if t.role == "modifier" and t.kernel == kernel:
                    sub.addAction(t.label).triggered.connect(lambda *_, k=t.id: self.add_modifier(k))
        self.btn_add.setMenu(menu)
        self.btn_del = QPushButton("Remove")
        self.btn_del.clicked.connect(self.remove_current)
        self.btn_up = QPushButton("Up")
        self.btn_up.clicked.connect(lambda: self.move_current(-1))
        self.btn_down = QPushButton("Down")
        self.btn_down.clicked.connect(lambda: self.move_current(1))
        for b in (self.btn_add, self.btn_del, self.btn_up, self.btn_down):
            row.addWidget(b)
        v.addLayout(row)
        row = QHBoxLayout()
        self.bar = QProgressBar()
        self.bar.setRange(0, 0)
        self.bar.setVisible(False)
        self.bar.setMaximumHeight(12)
        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.clicked.connect(self.cancel.emit)
        self.btn_eval = QPushButton("Evaluate")
        self.btn_eval.clicked.connect(self.evaluate.emit)
        row.addWidget(self.bar, 1)
        row.addWidget(self.btn_eval)
        row.addWidget(self.btn_cancel)
        v.addLayout(row)
        self.status = QLabel("No model stack: the part is a file (Load part), or start a stack above.")
        self.status.setWordWrap(True)
        v.addWidget(self.status)
        self.report = QPlainTextEdit()
        self.report.setReadOnly(True)
        self.report.setMaximumHeight(170)
        v.addWidget(self.report)

    # ---- data
    def set_model(self, model: Optional[Dict[str, object]], keep_row: bool = False):
        row = self.list.currentRow() if keep_row else 0
        self.model = model
        self.list.blockSignals(True)
        self.list.clear()
        if model is not None:
            src = MS.TOOLS[model["source"]["kind"]]
            it = QListWidgetItem("Source: {}".format(src.label))
            it.setFlags(it.flags() & ~Qt.ItemIsUserCheckable)
            self.list.addItem(it)
            for m in model["modifiers"]:
                t = MS.TOOLS[m["kind"]]
                it = QListWidgetItem("{}  [{}{}]".format(m.get("label") or t.label, t.kernel,
                                                         ", lossy" if t.lossy else ""))
                it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
                it.setCheckState(Qt.Checked if m.get("enabled", True) else Qt.Unchecked)
                it.setToolTip(t.identity)
                self.list.addItem(it)
        self.list.blockSignals(False)
        if self.list.count():
            self.list.setCurrentRow(max(0, min(row, self.list.count() - 1)))
        for b in (self.btn_add, self.btn_del, self.btn_up, self.btn_down, self.btn_eval):
            b.setEnabled(model is not None)
        self.picked.emit(self.current_item())

    def current_item(self) -> Optional[ModelItem]:
        r = self.list.currentRow()
        if self.model is None or r < 0:
            return None
        return ModelItem(self.model["source"], "source") if r == 0 else \
            ModelItem(self.model["modifiers"][r - 1], "modifier")

    def new_stack(self, kind: str):
        self.model = MS.Model.primitive(kind).to_dict()
        self.set_model(self.model)
        self.changed.emit()

    def add_modifier(self, kind: str):
        if self.model is None:
            return
        r = self.list.currentRow()
        at = len(self.model["modifiers"]) if r < 0 else r          # after the chosen row (row 0 is the source)
        self.model["modifiers"].insert(at, {"kind": kind, "params": MS.check_params(kind, "modifier", {}),
                                            "enabled": True, "label": ""})
        self.set_model(self.model)
        self.list.setCurrentRow(at + 1)
        self.changed.emit()

    def remove_current(self):
        r = self.list.currentRow()
        if self.model is None or r < 1:
            return
        del self.model["modifiers"][r - 1]
        self.set_model(self.model, keep_row=True)
        self.changed.emit()

    def move_current(self, d: int):
        r = self.list.currentRow()
        if self.model is None or r < 1:
            return
        mods = self.model["modifiers"]
        j = r - 1 + d
        if not 0 <= j < len(mods):
            return
        mods[r - 1], mods[j] = mods[j], mods[r - 1]
        self.set_model(self.model)
        self.list.setCurrentRow(j + 1)
        self.changed.emit()

    def _toggled(self, it):
        r = self.list.row(it)
        if self.model is None or r < 1:
            return
        on = it.checkState() == Qt.Checked
        if bool(self.model["modifiers"][r - 1].get("enabled", True)) != on:
            self.model["modifiers"][r - 1]["enabled"] = on
            self.changed.emit()

    # ---- state shown
    def set_busy(self, text: Optional[str]):
        self.bar.setVisible(text is not None)
        self.btn_cancel.setEnabled(text is not None)
        if text is not None:
            self.status.setStyleSheet("")
            self.status.setText(text)

    def show_error(self, text: str):
        theme.css(self.status, "color: {alert}; font-weight: bold")
        self.status.setText("Model error: the part was not changed.\n" + text)

    def show_report(self, rep: Dict[str, object]):
        self.status.setStyleSheet("")
        lo, hi = rep["bbox_min_mm"], rep["bbox_max_mm"]
        self.status.setText("Part: {} triangles, {:.1f} x {:.1f} x {:.1f} mm, {}{}".format(
            rep["triangles"], hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2],
            "closed, {:.4g} dm3".format(rep["volume_mm3"] / 1e6) if rep["closed"] else "OPEN mesh",
            "" if rep["exact_faces"] else "; exact faces lost at a lossy step"))
        lines = []
        for k, r in enumerate(rep["steps"]):
            s = "{} {} [{}] {} tris, {:.2f} s".format(k, r["label"], r["kernel"], r["triangles"], r["seconds"])
            if "cell_mm" in r:
                s += ", cell {:g} mm ({})".format(r["cell_mm"], r.get("cell_from", ""))
            dv = r.get("deviation")
            if dv:
                s += ", deviation from its input: {:.3f} mm two-sided (in {} / out {})".format(
                    dv["max_mm"], dv.get("inside_mm"), dv.get("outside_mm"))
            if "offset_error_max_mm" in r:
                s += ", offset error up to {:.3f} mm".format(r["offset_error_max_mm"])
            if "facet_sag_mm" in r:
                s += ", facet sag {:.4f} mm".format(r["facet_sag_mm"])
            if "groups" in r:
                s += ", {} face groups ({})".format(len(r["groups"]), ", ".join(sorted({g["kind"] for g in r["groups"]})))
            lines.append(s)
        lines += ["WARNING: " + w for w in rep["warnings"]]
        self.report.setPlainText("Units: mm\n" + "\n".join(lines))


class SelectPanel(QWidget):
    detect = Signal(str)               # method
    pick_mode = Signal(bool)
    filters_changed = Signal()
    grow = Signal(str)                 # "tangent" or "loop"
    clear = Signal()
    save = Signal(str)
    delete = Signal(str)
    show = Signal(str)
    assign = Signal(str)               # give the saved selection to the step being edited
    saved_picked = Signal(str)         # a saved selection became the current row
    repair_use = Signal()              # "Use this": apply the shown candidates (the only way a repair happens)
    repair_pick = Signal()             # "Pick again"
    repair_changed = Signal()          # another candidate was chosen in the list (shown, not applied)

    def __init__(self):
        super().__init__()
        v = QVBoxLayout(self)
        v.setContentsMargins(4, 4, 4, 4)
        row = QHBoxLayout()
        self.what = QComboBox()
        self.what.addItem("Edges", "edge")
        self.what.addItem("Faces", "face")
        self.what.setToolTip("What a click picks. An operation chosen below sets this from what it takes.")
        self.method = QComboBox()
        for m, lab in (("edges", "creases (edgedetect)"), ("crease", "faces by crease"), ("vsa", "planar proxies"),
                       ("roughness", "sawn / rough"), ("contours", "Scan contours")):
            self.method.addItem(lab, m)
        self.btn_detect = QPushButton("Detect")
        self.btn_detect.clicked.connect(lambda: self.detect.emit(self.method.currentData()))
        row.addWidget(self.what)
        row.addWidget(self.method, 1)
        row.addWidget(self.btn_detect)
        v.addLayout(row)
        # scan contours: the plane, the spacing of a family of planes, the cell and the coverage radius. Nothing is
        # prefilled: the cell and the coverage have no default (docs/EDGE_DETECT.md, "Scan contours")
        self.contour_box = QWidget()
        cv = QVBoxLayout(self.contour_box)
        cv.setContentsMargins(0, 0, 0, 0)
        self.contour: Dict[str, QLineEdit] = {}
        for keys in (("normal", "origin"), ("spacing", "cell", "coverage"), ("scan",)):
            crow = QHBoxLayout()
            for k in keys:
                lab, hint, tip = {
                    "normal": ("Plane normal", "x,y,z", "The normal of the slice plane, e.g. 0,0,1 for level sections"),
                    "origin": ("through", "x,y,z mm", "A point on the plane (mm, part frame)"),
                    "spacing": ("Spacing", "mm (empty: one plane)",
                                "Distance between the parallel planes; they pass through the point above"),
                    "cell": ("Cell", "mm or a stage",
                             "Point clouds: the slice grid cell in mm, or a tolerance stage (rough, semi, finish, "
                             "detail). No default. A mesh is sliced exactly and needs none"),
                    "coverage": ("Coverage", "mm or support",
                                 "Point clouds: a contour vertex farther than this from every scan point is masked "
                                 "and the contour ends there. mm, or 'support' (measured from the cloud). No default"),
                    "scan": ("Scan", "part, source or a file",
                             "part: the part mesh. source: the model stack's scan file. Or a scan file (mesh or "
                             "point cloud)"),
                }[k]
                e = QLineEdit()
                e.setPlaceholderText(hint)
                e.setToolTip(tip)
                self.contour[k] = e
                crow.addWidget(QLabel(lab))
                crow.addWidget(e, 1)
            cv.addLayout(crow)
        self.contour_box.setVisible(False)
        self.method.currentIndexChanged.connect(
            lambda *_: self.contour_box.setVisible(self.method.currentData() == "contours"))
        v.addWidget(self.contour_box)
        row = QHBoxLayout()
        row.addWidget(QLabel("For"))
        self.op = QComboBox()
        self.op.addItem("(any operation)", "")
        for k, o in sorted(SEL.OP_TABLE.items()):
            if o.accepts:
                self.op.addItem(catalog.BY_ID[k].label if k in catalog.BY_ID else k, k)
        self.op.setToolTip("Only what this operation takes can be picked")
        self.op.currentIndexChanged.connect(self._op_changed)
        row.addWidget(self.op, 1)
        v.addLayout(row)
        row = QGridLayout()                       # two rows of three: the tab fits a narrow dock
        self.kinds: Dict[str, QCheckBox] = {}
        for i, k in enumerate(EDGE_KINDS):
            c = QCheckBox(k)
            c.setChecked(True)
            c.toggled.connect(lambda *_: self.filters_changed.emit())
            self.kinds[k] = c
            row.addWidget(c, i // 3, i % 3)
        v.addLayout(row)
        self.planar = QCheckBox("planar faces only")
        self.planar.toggled.connect(lambda *_: self.filters_changed.emit())
        v.addWidget(self.planar)
        self.what.currentIndexChanged.connect(lambda *_: self.filters_changed.emit())
        row = QHBoxLayout()
        self.btn_pick = QPushButton("Pick in view")
        self.btn_pick.setCheckable(True)
        self.btn_pick.setToolTip("Click picks, Shift+click adds, double click grows (loop or tangent run)")
        self.btn_pick.toggled.connect(self.pick_mode.emit)
        self.btn_tan = QPushButton("Grow tangent")
        self.btn_tan.clicked.connect(lambda: self.grow.emit("tangent"))
        self.btn_loop = QPushButton("Grow loop")
        self.btn_loop.clicked.connect(lambda: self.grow.emit("loop"))
        self.btn_clear = QPushButton("Clear")
        self.btn_clear.clicked.connect(self.clear.emit)
        for b in (self.btn_pick, self.btn_tan, self.btn_loop, self.btn_clear):
            row.addWidget(b)
        v.addLayout(row)
        self.picks = QListWidget()
        self.picks.setMaximumHeight(90)
        v.addWidget(self.picks)
        row = QHBoxLayout()
        self.name = QLineEdit()
        self.name.setPlaceholderText("selection name")
        self.btn_save = QPushButton("Save selection")
        self.btn_save.clicked.connect(lambda: self.save.emit(self.name.text().strip()))
        row.addWidget(self.name, 1)
        row.addWidget(self.btn_save)
        v.addLayout(row)
        self.saved = QListWidget()
        self.saved.setToolTip("Saved selections. Red: it no longer resolves on the part; pick it again.")
        self.saved.itemDoubleClicked.connect(lambda it: self.show.emit(it.data(Qt.UserRole)))
        self.saved.currentItemChanged.connect(
            lambda it, _prev: self.saved_picked.emit(it.data(Qt.UserRole) if it is not None else ""))
        v.addWidget(self.saved, 1)
        # repair of a selection that no longer resolves: per lost item its nearest candidates. The chosen one is
        # highlighted in the view. It is applied by "Use this" only; nothing here applies one by itself
        self.repair_box = QWidget()
        rv = QVBoxLayout(self.repair_box)
        rv.setContentsMargins(0, 0, 0, 0)
        self.repair_info = QLabel("")
        self.repair_info.setWordWrap(True)
        theme.css(self.repair_info, "color: {alert}")
        rv.addWidget(self.repair_info)
        self.repair_rows_box = QVBoxLayout()
        rv.addLayout(self.repair_rows_box)
        self.repair_rows: List[tuple] = []          # (lost id, QComboBox of candidate ids; data None = not chosen)
        rrow = QHBoxLayout()
        self.btn_repair_use = QPushButton("Use this")
        self.btn_repair_use.setToolTip("Replace the lost items by the highlighted candidates. Recorded in the "
                                       "selection: old ids, new ids, distance moved")
        self.btn_repair_use.setEnabled(False)
        self.btn_repair_use.clicked.connect(self.repair_use.emit)
        self.btn_repair_pick = QPushButton("Pick again")
        self.btn_repair_pick.setToolTip("Pick the selection afresh in the view and save it under the same name")
        self.btn_repair_pick.clicked.connect(self.repair_pick.emit)
        rrow.addWidget(self.btn_repair_use)
        rrow.addWidget(self.btn_repair_pick)
        rv.addLayout(rrow)
        self.repair_box.setVisible(False)
        v.addWidget(self.repair_box)
        row = QHBoxLayout()
        self.btn_use = QPushButton("Use for the step")
        self.btn_use.setEnabled(False)
        self.btn_use.clicked.connect(lambda: self._emit_saved(self.assign))
        self.btn_del = QPushButton("Delete")
        self.btn_del.clicked.connect(lambda: self._emit_saved(self.delete))
        row.addWidget(self.btn_use)
        row.addWidget(self.btn_del)
        v.addLayout(row)
        self.status = QLabel("Detect, then pick in the view.")
        self.status.setWordWrap(True)
        v.addWidget(self.status)

    def _emit_saved(self, sig):
        it = self.saved.currentItem()
        if it is not None:
            sig.emit(it.data(Qt.UserRole))

    def _op_changed(self):
        op = self.op.currentData()
        if op:
            acc = SEL.OP_TABLE[op].accepts
            edges = any(k in acc for k in ("edge_chain", "closed_loop"))
            if not edges or (self.what.currentData() == "face" and "face_group" not in acc):
                self.what.setCurrentIndex(0 if edges else 1)
            if "face_group" in acc and not edges:
                self.what.setCurrentIndex(1)
        self.filters_changed.emit()

    def edge_kinds(self) -> List[str]:
        return [k for k, c in self.kinds.items() if c.isChecked()]

    def contour_request(self) -> Dict[str, object]:
        """The scan-contour fields as typed (studio.model_api.contour_params checks them)."""
        t = {k: e.text().strip() for k, e in self.contour.items()}
        req: Dict[str, object] = {"normal": t["normal"] or None, "origin": t["origin"] or None,
                                  "spacing": t["spacing"] or None, "coverage": t["coverage"] or None,
                                  "scan": t["scan"] or "part"}
        if t["cell"] in ("rough", "semi", "finish", "detail"):
            req["stage"] = t["cell"]
        elif t["cell"]:
            req["cell"] = t["cell"]
        return req

    def set_repair(self, name: str, info: str, rows: List[tuple]):
        """Show the repair row for selection `name`: rows = [(lost id, [(candidate id, text)], ambiguous)]. An
        ambiguous row starts on "(choose)"; "Use this" is enabled when every row has a candidate chosen."""
        while self.repair_rows_box.count():
            w = self.repair_rows_box.takeAt(0).widget()
            if w is not None:
                w.deleteLater()
        self.repair_rows = []
        for lost, cands, ambiguous in rows:
            cb = QComboBox()
            if ambiguous or not cands:
                cb.addItem("(choose: {} equally near)".format(len(cands)) if cands else "(no candidate: pick again)",
                           None)
            for cid, text in cands:
                cb.addItem(text, cid)
            cb.setToolTip("Lost: {}. The entry shown is highlighted in the view; it is not applied until "
                          "'Use this'".format(lost))
            cb.currentIndexChanged.connect(lambda *_: self._repair_changed())
            self.repair_rows_box.addWidget(cb)
            self.repair_rows.append((lost, cb))
        self.repair_info.setText(info)
        self.repair_box.setProperty("selection", name)
        self.repair_box.setVisible(bool(name))
        self._repair_changed(emit=False)

    def repair_choice(self) -> Dict[str, Optional[str]]:
        return {lost: cb.currentData() for lost, cb in self.repair_rows}

    def _repair_changed(self, emit: bool = True):
        ch = self.repair_choice()
        self.btn_repair_use.setEnabled(bool(ch) and all(v for v in ch.values()))
        if emit:
            self.repair_changed.emit()

    def say(self, text: str, error: bool = False):
        theme.css(self.status, "color: {alert}; font-weight: bold" if error else "")
        self.status.setText(text)


# ---------------------------------------------------------------- controller
class _Sess:
    """What studio.model_api's selection functions need of a Session, read from the studio window."""

    def __init__(self, studio):
        from . import api
        self._studio, self._api = studio, api
        self._es_cache: Dict[str, object] = {}
        self._part_weld = None

    station = property(lambda self: self._studio.station)
    part = property(lambda self: self._studio.part)
    path = property(lambda self: getattr(self._studio, "_station_path", "") or "")
    model_result = property(lambda self: self._ctl.result if self._ctl is not None else None)
    _model_eval = property(lambda self: self._ctl.evaluator if self._ctl is not None else None)
    tolerance_profile = property(lambda self: getattr(self._studio, "tolerance_profile", None))
    _ctl = None

    def _prog(self, name):
        return next(p for p in self._studio.station.programs if p.name == name)


class ModelController(QObject):
    def __init__(self, studio):
        super().__init__(studio)
        self.studio = studio
        self.panel = ModelPanel()
        self.select = SelectPanel()
        self.sess = _Sess(studio)
        self.sess._ctl = self
        self.evaluator = MS.Evaluator()
        self.repair_name = ""                      # the unresolved selection whose candidates are shown
        self.result: Optional[MS.ModelResult] = None
        self.error: Optional[str] = None           # the last evaluation's error (the part was left as it was)
        self._gen = 0
        self._worker = None
        self._again = False
        self._threads = []
        self._det_gen = 0
        self._det_busy = False
        self._after_detect = []
        self.es = None                             # the EdgeSet being picked on
        self.es_params: Optional[Dict[str, object]] = None
        self.picked: List[str] = []
        self.pick_kind = "edge_chain"
        self.hover: Optional[str] = None
        self.status: Dict[str, Dict[str, object]] = {}     # saved selection name -> resolve result
        self.target_step = None                    # the step whose Properties opened the selection tool
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(350)               # edits are grouped: one evaluation after typing stops
        self._timer.timeout.connect(self.evaluate)
        p, s = self.panel, self.select
        p.changed.connect(self.model_edited)
        p.picked.connect(self._row_picked)
        p.cancel.connect(self.cancel)
        p.evaluate.connect(self.evaluate)
        s.detect.connect(self.detect)
        s.pick_mode.connect(self.set_pick_mode)
        s.filters_changed.connect(self._filters)
        s.grow.connect(self.grow)
        s.clear.connect(self.clear_picks)
        s.save.connect(self.save_selection)
        s.delete.connect(self.delete_selection)
        s.show.connect(self.show_selection)
        s.assign.connect(self.assign_to_step)
        s.saved_picked.connect(self.show_repair)
        s.repair_use.connect(self.use_candidates)
        s.repair_pick.connect(self.pick_again)
        s.repair_changed.connect(self._draw)
        self._prev_click = None
        self._picking = False
        studio.view.win.installEventFilter(self)

    CLOSE_WAIT_S = 10.0                    # closing waits this long for the model and detection workers in all

    def shutdown(self):
        """The window closes: stop the workers at their next step and wait for their threads (bounded). A thread
        still running after the wait is parked (studio.app._park: never destroyed running, waited for at exit) and
        named in `parked`."""
        import time
        self._again = False
        self._timer.stop()
        if self._worker is not None:
            self._worker.cancel.set()
        for th, wk in list(self._threads):
            if hasattr(wk, "cancel"):
                wk.cancel.set()
            th.quit()
        t_end = time.monotonic() + self.CLOSE_WAIT_S
        self.parked = []
        for th, wk in list(self._threads):
            if not th.wait(int(max(0.05, t_end - time.monotonic()) * 1000)):
                from .app import _park
                _park(th, wk)
                self.parked.append(type(wk).__name__)
        self._threads = []

    # ---------------------------------------------------------------- model stack
    def load_station(self):
        """A station was opened or cleared: show its stack and selections; evaluate the stack."""
        st = self.studio.station
        self.result, self.error, self.es, self.picked = None, None, None, []
        self.sess._es_cache, self.sess._part_weld = {}, None
        self.status, self.repair_name = {}, ""
        self.select.set_repair("", "", [])
        self.studio._issues_ex = None              # the Issues rows of the station before do not belong to this one
        base = getattr(self.studio, "_station_path", "")
        from pathlib import Path
        self.evaluator = MS.Evaluator(str(Path(base).resolve().parent) if base else "")
        self.panel.set_model(st.part_model)
        self.refresh_saved()
        self._draw()
        if st.part_model is not None:
            self.evaluate()
        elif st.selections and self.studio.part is not None:
            jobs = self._needed_params()
            if jobs:
                self._detect_jobs(jobs, self._after_part_detect)

    def _row_picked(self, item):
        tabs = getattr(self.studio, "objects_tabs", None)
        if item is not None and tabs is not None and tabs.currentWidget() is self.panel:
            self.studio.props.show_step(item)

    def _state(self, event: str) -> None:
        """Tell the window's state machine (studio.states, region Model or Detection) what happens here."""
        f = getattr(self.studio, "_model_event", None)
        if f is not None:
            f(event)

    def model_edited(self):
        """The stack changed (a row or a parameter): store it in the station and evaluate after a short pause."""
        self.studio.station.part_model = self.panel.model
        self._timer.start()
        self._state("MODEL_EDITED")

    def item_edited(self):
        r = self.panel.list.currentRow()
        it = self.panel.current_item()
        if it is not None and r >= 1:
            self.panel.list.blockSignals(True)
            t = MS.TOOLS[it.kind]
            self.panel.list.item(r).setText("{}  [{}{}]".format(it.title(), t.kernel, ", lossy" if t.lossy else ""))
            self.panel.list.blockSignals(False)
        self.model_edited()

    def busy(self) -> bool:
        return self._worker is not None

    def evaluate(self):
        """Evaluate the station's stack in a worker thread. A change made while one runs cancels it and runs again."""
        model = self.studio.station.part_model
        if model is None:
            self._state("MODEL_STOPPED")               # nothing to evaluate (the stack was removed)
            return False
        if self._worker is not None:
            self._again = True
            self._worker.cancel.set()
            self._state("MODEL_RESTART")
            return False
        self._gen += 1
        self._state("MODEL_STARTED")
        th = QThread(self)
        pp = getattr(self.studio, "progress_panel", None)       # the studio's progress panel (studio.progress_ui)
        self._op = None if pp is None else pp.begin(
            "Model evaluation", 1 + sum(1 for m in model.get("modifiers", []) if m.get("enabled", True)),
            on_cancel=self.cancel)
        wk = ModelWorker(self.evaluator, model, self._gen, "" if self._op is None else self._op.token)
        wk.moveToThread(th)
        th.started.connect(wk.run)
        wk.progress.connect(self._progress)
        if pp is not None:
            wk.event.connect(pp.on_event)
        wk.done.connect(self._evaluated)
        wk.done.connect(th.quit)
        self._threads.append((th, wk))
        self._worker = wk
        self.panel.set_busy("Evaluating the model ...")
        th.start()
        return True

    def cancel(self):
        if self._worker is not None:
            self._worker.cancel.set()
            self.panel.set_busy("Cancelling: the step in work finishes first ...")
            self._state("CANCEL_MODEL")

    def _progress(self, text):
        self.panel.status.setText(text)
        self.studio.statusBar().showMessage(text)

    def _evaluated(self, gen, res, part, err):
        self._worker = None
        self._threads = [(t, w) for t, w in self._threads if w.gen != gen]
        self.panel.set_busy(None)
        pp, op = getattr(self.studio, "progress_panel", None), getattr(self, "_op", None)
        self._op = None
        if pp is not None and op is not None:
            if self._again or err == ModelWorker.CANCELLED:
                pp.end(op, "cancel", note="The model was edited: it is evaluated again." if self._again
                       else "The part was not changed.")
            elif err:
                pp.end(op, "fail", note="The part was not changed. The Model tab has the reason.")
            else:
                pp.end(op, facts=["{:,} triangles".format(len(part[0]))])
        if self._again:                            # edited while evaluating: only the newest stack counts
            self._again = False
            self.evaluate()                        # reports MODEL_STARTED, or MODEL_STOPPED without a stack
            return
        st = self.studio
        self._state("MODEL_STOPPED" if err == ModelWorker.CANCELLED else "MODEL_FAILED" if err else "MODEL_FINISHED")
        if self._timer.isActive():                 # an edit made meanwhile waits for its evaluation
            self._state("MODEL_EDITED")
        if err == ModelWorker.CANCELLED:
            self.panel.status.setText("Model evaluation cancelled: the part was not changed.")
            st.say("Model evaluation cancelled: the part was not changed")
            return
        if err:
            self.error = str(err)
            self.panel.show_error(self.error)
            st.say("Model error (the part was not changed): " + self.error)
            return
        from . import cam
        self.error, self.result = None, res
        st.part_tris, st.part = part[0], part
        st.station.part_path = ""
        st.station.stock = {k: float(v) for k, v in cam.stock_box(part[0], 5.0).items()}
        if hasattr(st, "_part_replaced"):
            st._part_replaced()                    # a result made for the old part is outdated (studio.states)
        # a stack that changed the part clears the ruled-face file made for the old one (model_api.check_ruled)
        cleared = model_api.check_ruled(st.station, self.evaluator, res)
        if cleared is not None:
            res.warnings.append("ERROR for the wire and disc ruled steps: " + cleared["reason"])
        rep = res.report()
        self.panel.show_report(rep)
        st._refresh_scene()
        st._update_checklist()
        st.say("Model: {} triangles, units mm{}".format(rep["triangles"], "".join(
            "\n  WARNING: " + w for w in rep["warnings"])))
        if cleared is not None:
            st.say("ERROR: ruled faces must be recomputed for the modelled part. " + cleared["reason"])
        self._issues_changed()
        self.sess._es_cache, self.sess._part_weld = {}, None
        self.es, self.picked, self.hover = None, [], None
        self._draw()
        jobs = self._needed_params()
        if self.es_params is not None and self.es_params not in jobs:
            jobs.append(self.es_params)
        if jobs:
            self._detect_jobs(jobs, self._after_part_detect)

    # ---------------------------------------------------------------- detection
    def _needed_params(self, prog=None) -> List[Dict[str, object]]:
        """Detection parameter sets of the saved selections (those a program uses when one is given) that are not
        in the cache for the current part."""
        st = self.studio.station
        names = None if prog is None else {str(s.params.get("selection") or "") for s in prog.steps}
        out = []
        for n, rec in (st.selections or {}).items():
            if names is not None and n not in names:
                continue
            p = dict(rec.get("params") or {})
            if json.dumps(p, sort_keys=True, default=str) not in self._cache() and p not in out:
                out.append(p)
        return out

    def _cache(self) -> Dict[str, object]:
        part = self.studio.part
        if part is None:
            return {}
        w = self.sess._part_weld
        if w is None or w[0] is not part[0]:
            self.sess._es_cache = {}
        return self.sess._es_cache

    def _detect_jobs(self, jobs, then=None):
        if self.studio.part is None:
            self.select.say("No part to detect on.", error=True)
            return False
        if then is not None:
            self._after_detect.append(then)
        if self._det_busy:
            self._queued = (self._queued if getattr(self, "_queued", None) else []) + list(jobs)
            return True
        V, F = model_api._part_VF(self.sess)
        self._det_gen += 1
        self._det_busy = True
        self._state("DETECT_STARTED")
        th = QThread(self)
        wk = DetectWorker(V, F, jobs, self._det_gen, lambda c, VF: model_api.contour_es(self.sess, c, VF))
        wk.tris = self.studio.part[0]
        pp = getattr(self.studio, "progress_panel", None)
        self._det_op = None if pp is None else pp.begin("Detecting edges and faces", len(jobs), keep_summary=False)
        if pp is not None:
            wk.token = self._det_op.token
            wk.event.connect(pp.on_event)
        wk.moveToThread(th)
        th.started.connect(wk.run)
        wk.progress.connect(self._det_progress)
        wk.done.connect(self._detected)
        wk.done.connect(th.quit)
        self._threads.append((th, wk))
        self.select.btn_detect.setEnabled(False)
        self.select.say("Detecting ...")
        th.start()
        return True

    def _det_progress(self, text):
        self.select.status.setText(text)
        self.studio.statusBar().showMessage(text)

    def _detected(self, gen, out, err):
        self._det_busy = False
        self._state("DETECT_FINISHED")
        self.select.btn_detect.setEnabled(True)
        pp, op = getattr(self.studio, "progress_panel", None), getattr(self, "_det_op", None)
        self._det_op = None
        if pp is not None and op is not None:
            pp.end(op, "fail" if err else "finish", note="The Select tab has the reason." if err else "")
        wk = next((w for _, w in self._threads if isinstance(w, DetectWorker) and w.gen == gen), None)
        self._threads = [(t, w) for t, w in self._threads if w is not wk]
        part = self.studio.part
        if wk is not None and part is not None and wk.tris is part[0]:      # else: the part changed meanwhile
            self._cache().update(out)
            for es in out.values():        # also under its full parameter set, as a saved selection records it
                self._cache().setdefault(json.dumps(json.loads(json.dumps(es.params)), sort_keys=True, default=str),
                                         es)
        if err:
            self.select.say("Detection failed: " + err, error=True)
            self.studio.say("Detection failed: " + err)
        queued, self._queued = getattr(self, "_queued", None), None
        if queued:
            self._detect_jobs(queued)
            return
        then, self._after_detect = self._after_detect, []
        for f in then:
            f()

    def detect(self, method: str = "edges"):
        """Detect edges or face groups on the part with the panel's method (a worker thread). "contours": sections
        of a scan on the panel's plane(s) (lithocam.scancontour)."""
        if method == "contours":
            try:
                c = model_api.contour_params(self.select.contour_request(), self.sess.tolerance_profile)
            except (ValueError, MS.ModelError) as e:
                self.select.say("Scan contours: {}".format(e), error=True)
                return False
            self.es_params = {"contour": c}
            self.select.kinds["section"].setChecked(True)
            return self._detect_jobs([self.es_params], self._after_part_detect)
        params = {"smooth_lines": False} if method == "edges" else {"segment": method}
        if method == "roughness":
            params.update(measure="tensor", min_rough_frac=0.01, min_area_frac=0.005)
        self.es_params = params
        return self._detect_jobs([params], self._after_part_detect)

    def _after_part_detect(self):
        if self.es_params is not None:
            self.es = self._cache().get(json.dumps(self.es_params, sort_keys=True, default=str))
        self.picked = [i for i in self.picked if self._has(i)]
        self.resolve_all()
        if self.es is not None and "contour" in self.es.params:
            x = self.es.stats
            self.select.say("{} scan contours on {} plane(s): {} closed, {} open; masked {:.1f} mm of {:.1f} mm "
                            "traced{}. Pick in the view.".format(
                                len(self.es.chains), x.get("planes"), x.get("closed"), x.get("open"),
                                x.get("masked_length_mm") or 0.0, x.get("traced_length_mm") or 0.0,
                                "; cell {:g} mm, coverage {:.3g} mm ({}), deviation from the zero set up to {:.2g} mm"
                                .format(x["cell_mm"], x["coverage_mm"], x.get("coverage_from", ""),
                                        x.get("zero_dev_max_mm") or 0.0) if x.get("cell_mm") else
                                "; a mesh, sliced exactly"))
        elif self.es is not None:
            self.select.say("{} chains ({}), {} face groups. Pick in the view.".format(
                len(self.es.chains), ", ".join("{} {}".format(v, k) for k, v in sorted(self.es.counts().items())) or
                "none", len(self.es.groups)))
        self._show_picks()
        self._draw()

    def _has(self, i: str) -> bool:
        return self.es is not None and (any(c.id == i for c in self.es.chains) or
                                        any(g.id == i for g in self.es.groups))

    # ---------------------------------------------------------------- picking
    def offered(self) -> Dict[str, List[str]]:
        """Ids the current filters offer: {"edge_chain": [...], "face_group": [...]}."""
        if self.es is None:
            return {"edge_chain": [], "face_group": []}
        s = self.select
        op = s.op.currentData()
        kinds = set(s.edge_kinds())
        ch = [c.id for c in self.es.chains if c.kind in kinds]
        gr = [g.id for g in self.es.groups if g.planar or not s.planar.isChecked()]
        if op:
            ok = SEL.pickable(op, self.es)
            allow = set(ok.get("edge_chain", [])) | set(ok.get("closed_loop", []))
            ch = [i for i in ch if i in allow]
            gr = [i for i in gr if i in set(ok.get("face_group", []))]
        return {"edge_chain": ch, "face_group": gr}

    def ray(self, px: float, py: float):
        """The eye ray through a pixel of the 3D view, in part coordinates (mm)."""
        o, d = self.studio.view.win.camera_model().ray(px, py)
        W = np.linalg.inv(self.studio._scene_work())
        return (W[:3, :3] @ o + W[:3, 3]) * 1000.0, W[:3, :3] @ d

    def pick_at(self, px: float, py: float):
        """What a click at this pixel picks under the current filters (edgeselect.Pick or None)."""
        if self.es is None:
            return None
        o, d = self.ray(px, py)
        cam_ = self.studio.view.win.camera_model()
        focal = 0.5 * cam_.height / math.tan(math.radians(cam_.fov_y_deg) / 2)
        off = self.offered()
        if self.select.what.currentData() == "edge":
            if not off["edge_chain"]:
                return None
            return SEL.pick_chain(self.es, o, d, tol=0.002, tol_deg=math.degrees(math.atan(PICK_PX / focal)),
                                  ids=off["edge_chain"])
        return SEL.pick_group(self.es, o, d, ids=off["face_group"]) if off["face_group"] else None

    def click(self, px: float, py: float, add: bool = False):
        hit = self.pick_at(px, py)
        if hit is None:
            if not add:
                self.select.say("Nothing pickable under the cursor (check the filters and the operation).")
            return None
        self.toggle(hit.id, add)
        return hit

    def toggle(self, item_id: str, add: bool = False):
        kind = "face_group" if self.es is not None and any(g.id == item_id for g in self.es.groups) else "edge_chain"
        if kind != self.pick_kind or not add:
            keep = self.picked if (add and kind == self.pick_kind) else []
            self.picked, self.pick_kind = list(keep), kind
        if item_id in self.picked:
            self.picked.remove(item_id)
        else:
            self.picked.append(item_id)
        self._show_picks()
        self._draw()

    def grow(self, how: str):
        """Extend every picked chain: 'tangent' along the tangent-continuous run, 'loop' around the adjacent face."""
        if self.es is None or self.pick_kind != "edge_chain" or not self.picked:
            self.select.say("Pick an edge first.", error=True)
            return
        out: List[str] = []
        try:
            for i in self.picked:
                for j in (SEL.grow_tangent(self.es, i) if how == "tangent" else SEL.grow_loop(self.es, i)):
                    if j not in out:
                        out.append(j)
        except ValueError as e:
            self.select.say("Grow {}: {}".format(how, e), error=True)
            return
        self.picked = out
        self._show_picks()
        self._draw()

    def clear_picks(self):
        self.picked, self.hover = [], None
        self._show_picks()
        self._draw()

    def _show_picks(self):
        w = self.select.picks
        w.clear()
        if self.es is None:
            return
        for i in self.picked:
            if self.pick_kind == "face_group":
                g = self.es.group(i)
                w.addItem("{}  {}  {:.0f} mm2".format(i, g.kind, g.area))
            else:
                c = self.es.get(i)
                w.addItem("{}  {}  {:.1f} mm{}".format(i, c.kind, c.length, "  closed" if c.closed else ""))

    def _filters(self):
        self._draw()

    def set_pick_mode(self, on: bool):
        win = self.studio.view.win
        if on and not self._picking:
            self._prev_click, win.on_click = win.on_click, self._clicked
        elif not on and self._picking:
            win.on_click, self._prev_click = self._prev_click, None
            self.hover = None
        self._picking = bool(on)
        if self.select.btn_pick.isChecked() != bool(on):
            self.select.btn_pick.blockSignals(True)
            self.select.btn_pick.setChecked(bool(on))
            self.select.btn_pick.blockSignals(False)
        if on and self.es is None:
            self.detect(self.select.method.currentData())
        self._draw()

    def _clicked(self, x, y):
        from PySide6.QtWidgets import QApplication
        self.click(x, y, add=bool(QApplication.keyboardModifiers() & Qt.ShiftModifier))

    def eventFilter(self, obj, ev):
        if self._picking and self.es is not None:
            if ev.type() == QEvent.MouseButtonDblClick and ev.button() == Qt.LeftButton:
                p = ev.position()
                hit = self.pick_at(p.x(), p.y())
                if hit is not None and hit.kind == "edge_chain":
                    self.picked, self.pick_kind = [hit.id], "edge_chain"
                    op = self.select.op.currentData()
                    acc = SEL.OP_TABLE[op].accepts if op else {}
                    self.grow("loop" if ("closed_loop" in acc and "edge_chain" not in acc) else "tangent")
                    return True
            elif ev.type() == QEvent.MouseMove and ev.buttons() == Qt.NoButton:
                p = ev.position()
                hit = self.pick_at(p.x(), p.y())
                h = hit.id if hit is not None else None
                if h != self.hover:
                    self.hover = h
                    self._draw()
        return False

    # ---------------------------------------------------------------- saved selections
    def open_for_step(self, step):
        """Open the selection tool for one operation (the button in its Properties): only what it takes is offered;
        saving gives the selection to the step."""
        self.target_step = step
        s = self.select
        i = s.op.findData(step.kind)
        if i >= 0:
            s.op.setCurrentIndex(i)
        s.btn_use.setEnabled(True)
        s.name.setText(str(step.params.get("selection") or ""))
        s.say("Selection for '{}': pick, name it, save. It is given to the step.".format(step.title()))
        if hasattr(self.studio, "objects_tabs"):
            self.studio.objects_tabs.setCurrentWidget(s)
        self.set_pick_mode(True)

    def save_selection(self, name: str):
        api = self.sess._api
        s = self.select
        if not name or not name.replace("_", "").replace("-", "").isalnum():
            s.say("Give the selection a name (letters, digits, _ and -).", error=True)
            return False
        if self.es is None or not self.picked:
            s.say("Nothing is picked.", error=True)
            return False
        op = s.op.currentData() or ""
        kind = self.pick_kind
        try:
            if kind == "edge_chain" and op and "edge_chain" not in SEL.OP_TABLE[op].accepts:
                kind = "closed_loop"
            sel = SEL.make_selection(self.es, self.picked, kind, op)
        except (ValueError, KeyError) as e:
            s.say("Not saved: {}".format(e), error=True)
            return False
        st = self.studio.station
        if st.selections is None:
            st.selections = {}
        st.selections[name] = json.loads(sel.to_json())
        self.refresh_saved()
        self.resolve_all()
        s.say("Saved '{}': {} {}.".format(name, len(sel.ids), sel.kind.replace("_", " ")))
        if self.target_step is not None:
            self.assign_to_step(name)
        del api
        return True

    def assign_to_step(self, name: str):
        step = self.target_step
        if step is None:
            self.select.say("Open the selection from an operation's Properties (Pick ...) to give it to a step.",
                            error=True)
            return False
        step.params["selection"] = name
        try:
            w = model_api.fill_step(self.sess, step)
        except self.sess._api.ApiError as e:
            step.params.pop("selection", None)
            self.select.say(str(e), error=True)
            return False
        self.select.say("'{}' now drives {}: {}.".format(name, step.title(), ", ".join(w or {})))
        self.studio.props.selections = sorted(self.studio.station.selections or {})
        if self.studio.props.step is step:
            self.studio.props.show_step(step)
        return True

    def delete_selection(self, name: str):
        try:
            model_api.remove_selection(self.sess, name)
        except self.sess._api.ApiError as e:
            self.select.say(str(e), error=True)
            return False
        self.status.pop(name, None)
        self.refresh_saved()
        self._issues_changed()
        return True

    # ---- an unresolved selection: candidates shown, applied only by the user's click
    def show_repair(self, name: str = ""):
        """Show the repair row for an unresolved saved selection: per lost item its nearest candidates, the nearest
        highlighted in the view (two equally near: none until the user chooses). Nothing is applied here."""
        res = self.status.get(name) if name else None
        rec = (self.studio.station.selections or {}).get(name) if name else None
        if not res or res.get("ok") or rec is None or "missing" not in res:
            if self.repair_name:
                self.repair_name = ""
                self.select.set_repair("", "", [])
                self._draw()
            return False
        key = json.dumps(dict(rec.get("params") or {}), sort_keys=True, default=str)
        es = self._cache().get(key)
        if es is None:
            return False
        rows = []
        for lost in res["missing"]:
            cands = []
            for cid, mism, moved in res.get("nearest", {}).get(lost, []):
                try:
                    x = es.group(cid) if rec["kind"] == "face_group" else es.get(cid)
                except (KeyError, StopIteration):
                    continue
                size = "{:.0f} mm2".format(x.area) if rec["kind"] == "face_group" else "{:.1f} mm".format(x.length)
                cands.append((cid, "{}  {} {}  moved {:.3g} mm  (mismatch {:.3g})".format(cid, x.kind, size, moved,
                                                                                           mism)))
            rows.append((lost, cands, lost in res.get("ambiguous", [])))
        self.repair_name = name
        self.es, self.es_params = es, dict(rec.get("params") or {})
        self.pick_kind = "face_group" if rec["kind"] == "face_group" else "edge_chain"
        self.picked = [i for i in rec["ids"] if self._has(i)]
        if rec["kind"] != "face_group":
            for k in {es.get(c).kind for _, cs, _ in rows for c, _ in cs}:
                if k in self.select.kinds:
                    self.select.kinds[k].setChecked(True)
        self.select.set_repair(name, "'{}' does not resolve: {} of {} lost. The candidate shown is highlighted in "
                               "the view. Nothing is applied until you click.".format(
                                   name, len(res["missing"]), len(rec["ids"])), rows)
        self._show_picks()
        self._draw()
        return True

    def repair_candidates(self) -> Dict[str, Optional[str]]:
        """{lost id: the candidate shown for it, or None when none is chosen} of the selection being repaired."""
        return self.select.repair_choice() if self.repair_name else {}

    def use_candidates(self):
        """ "Use this": repair the selection with the candidates shown (studio.model_api.repair_selection). Refused
        while a lost item has no chosen candidate."""
        name = self.repair_name
        choice = self.repair_candidates()
        if not name or not choice or not all(choice.values()):
            self.select.say("Choose a candidate for every lost item first, or pick again.", error=True)
            return False
        try:
            out = model_api.repair_selection(self.sess, name, candidate=dict(choice))
        except self.sess._api.ApiError as e:
            self.select.say(str(e), error=True)
            return False
        self.repair_name = ""
        self.select.set_repair("", "", [])
        self.resolve_all()
        text = "Repaired '{}': {}.".format(name, "; ".join("{} -> {} (moved {:.3g} mm)".format(
            r["old"], r["new"], r["moved_mm"]) for r in out["replaced"]))
        self.select.say(text)
        self.studio.say(text + " Recorded in the selection (repairs).")
        return True

    def pick_again(self):
        """ "Pick again": open the unresolved selection for a fresh pick; saving under its name replaces it."""
        name = self.repair_name
        rec = (self.studio.station.selections or {}).get(name)
        if rec is None:
            return False
        s = self.select
        i = s.op.findData(rec.get("op") or "")
        if i >= 0:
            s.op.setCurrentIndex(i)
        s.name.setText(name)
        self.repair_name = ""
        s.set_repair("", "", [])
        s.say("Pick '{}' again in the view, then Save selection: it replaces the old one.".format(name))
        self.set_pick_mode(True)
        self._show_picks()
        self._draw()
        return True

    def issue_rows(self) -> List[tuple]:
        """Rows for the studio's Issues list from the model side: (severity, text, 0-based step or None). A cleared
        ruled-face file is an error on every wire and disc ruled step (a warning when no step uses it); a saved
        selection that does not resolve is an error on the steps that use it."""
        st = self.studio.station
        rows = []
        prog = self.studio._current_program() if hasattr(self.studio, "_current_program") else None
        steps = list(prog.steps) if prog is not None else []
        c = getattr(st, "ruled_cleared", None)
        if c and not st.ruled_path:
            users = [i for i, s in enumerate(steps) if s.kind in RULED_KINDS]
            text = "[RULED_STALE] ruled faces must be recomputed for the modelled part ({})".format(c.get("reason", ""))
            for i in users:
                rows.append(("error", "Error     step {}: {}".format(i + 1, text), i))
            if not users:
                rows.append(("warning", "Warning   " + text, None))
        for n, res in sorted(self.status.items()):
            if res.get("ok"):
                continue
            users = [i for i, s in enumerate(steps) if s.params.get("selection") == n]
            text = "[SELECTION] selection '{}' does not resolve on the current part: {}".format(n, res.get("message", ""))
            for i in users:
                rows.append(("error", "Error     step {}: {}".format(i + 1, text), i))
            if not users:
                rows.append(("warning", "Warning   " + text, None))
        return rows

    def _issues_changed(self):
        f = getattr(self.studio, "_model_issues_changed", None)
        if f is not None:
            f()

    def show_selection(self, name: str):
        """Highlight a saved selection in the view (its ids on the detection it was made with)."""
        rec = (self.studio.station.selections or {}).get(name)
        if rec is None:
            return
        p = dict(rec.get("params") or {})
        key = json.dumps(p, sort_keys=True, default=str)

        def go():
            es = self._cache().get(key)
            if es is None:
                return
            self.es, self.es_params = es, p
            self.pick_kind = "face_group" if rec["kind"] == "face_group" else "edge_chain"
            self.picked = [i for i in rec["ids"] if self._has(i)]
            self.select.what.setCurrentIndex(1 if self.pick_kind == "face_group" else 0)
            self._show_picks()
            self._draw()
        if key in self._cache():
            go()
        else:
            self._detect_jobs([p], go)

    def refresh_saved(self):
        w = self.select.saved
        w.clear()
        st = self.studio.station
        for n, rec in sorted((st.selections or {}).items()):
            res = self.status.get(n)
            txt = "{}  ({} {})".format(n, len(rec["ids"]), rec["kind"].replace("_", " "))
            it = QListWidgetItem(txt + ("" if res is None else "  ok" if res["ok"] else "  DOES NOT RESOLVE"))
            it.setData(Qt.UserRole, n)
            if res is not None and not res["ok"]:
                theme.tint(it, "alert")
                it.setToolTip(res["message"])
            w.addItem(it)
        self.studio.props.selections = sorted(st.selections or {})

    def resolve_all(self) -> List[str]:
        """Resolve every saved selection whose detection is in the cache; returns the error lines. The list shows
        the failing ones in red and the log names them."""
        st = self.studio.station
        errs = []
        self.status = {}
        for n, rec in (st.selections or {}).items():
            key = json.dumps(dict(rec.get("params") or {}), sort_keys=True, default=str)
            if self.studio.part is None or key not in self._cache():
                continue
            try:
                self.status[n] = model_api.resolve_selection(self.sess, n)
            except self.sess._api.ApiError as e:
                self.status[n] = {"ok": False, "message": str(e)}
            if not self.status[n]["ok"]:
                users = ["{} step {}".format(p.name, i + 1) for p in st.programs for i, s in enumerate(p.steps)
                         if s.params.get("selection") == n]
                errs.append("selection '{}' does not resolve on the current part{}: {}".format(
                    n, " (used by {})".format(", ".join(users)) if users else "", self.status[n]["message"]))
        self.refresh_saved()
        for e in errs:
            self.studio.say("ERROR: " + e)
        # the first unresolved selection gets its repair row (candidates shown, never applied here)
        bad = [n for n in sorted(self.status) if not self.status[n].get("ok") and "missing" in self.status[n]]
        want = self.repair_name if self.repair_name in bad else (bad[0] if bad else "")
        if want:
            for k in range(self.select.saved.count()):
                if self.select.saved.item(k).data(Qt.UserRole) == want:
                    self.select.saved.blockSignals(True)
                    self.select.saved.setCurrentRow(k)
                    self.select.saved.blockSignals(False)
            self.show_repair(want)
        else:
            self.show_repair("")
        self._issues_changed()
        return errs

    def prepare_program(self, prog, then) -> Optional[List[str]]:
        """Before Generate: refill every step of `prog` from its named selection. Returns the list of errors (empty:
        go on), or None when a detection had to be started first; `then` is called when it is done."""
        if not any(s.params.get("selection") for s in prog.steps):
            return []
        if self.busy():
            return ["the model stack is still evaluating; Generate again when it is done"]
        if self.studio.part is None:
            return ["steps use a selection but there is no part"]
        jobs = self._needed_params(prog)
        if jobs:
            self._detect_jobs(jobs, then)
            return None
        errs = []
        for i, st in enumerate(prog.steps):
            try:
                model_api.fill_step(self.sess, st, i)
            except self.sess._api.ApiError as e:
                errs.append(str(e))
        return errs

    # ---------------------------------------------------------------- overlay
    def overlay(self):
        """(line segments (m, 2, 3) mm, colours (m, 3), highlight triangles (k, 3, 3) mm, colours (k, 3)) of the
        detection, the hover and the picks, as drawn in the view."""
        es = self.es
        if es is None:
            return np.zeros((0, 2, 3)), np.zeros((0, 3)), np.zeros((0, 3, 3)), np.zeros((0, 3))
        off = self.offered()
        okc = set(off["edge_chain"]) if self.select.what.currentData() == "edge" else set()
        cand = {v for v in self.repair_candidates().values() if v}
        segs, cols = [], []
        if self.repair_name:
            rec = (self.studio.station.selections or {}).get(self.repair_name) or {}
            lost = set(self.status.get(self.repair_name, {}).get("missing", []))
            for it in rec.get("items", []):
                if it.get("id") in lost and "mid" in it:           # where the lost chain was: start, mid, end
                    Q = np.array([it["start"], it["mid"], it["end"]], float)
                    segs.append(np.stack([Q[:-1], Q[1:]], 1))
                    cols.append(np.tile(np.array(LOST_COLOUR), (2, 1)))
        for c in es.chains:
            P = c.closed_points()
            if len(P) < 2:
                continue
            col = np.array(theme.rgb(KIND_TOKEN.get(c.kind, "edge_other")))
            if c.id in cand:
                col = np.array(CAND_COLOUR)
            elif c.id in self.picked:
                col = np.array(PICK_COLOUR)
            elif c.id == self.hover:
                col = np.array(HOVER_COLOUR)
            elif c.id not in okc:
                col = col * DIM
            segs.append(np.stack([P[:-1], P[1:]], 1))
            cols.append(np.tile(col, (len(P) - 1, 1)))
        tris, tcol = [], []
        for gid, col in [(g, PICK_COLOUR) for g in self.picked if self.pick_kind == "face_group"] + \
                [(g, CAND_COLOUR) for g in sorted(cand) if self.pick_kind == "face_group"] + \
                ([(self.hover, HOVER_COLOUR)] if self.hover and self.hover not in self.picked else []):
            try:
                g = es.group(gid)
            except (KeyError, ValueError, StopIteration):
                continue
            T = es.V[es.F[g.faces]]
            n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
            n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-300)
            tris.append(T + (1e-4 * es.diagonal) * n[:, None, :])      # just above the part's own triangles
            tcol.append(np.tile(np.array(col), (len(T), 1)))
        return (np.concatenate(segs) if segs else np.zeros((0, 2, 3)),
                np.concatenate(cols) if cols else np.zeros((0, 3)),
                np.concatenate(tris) if tris else np.zeros((0, 3, 3)),
                np.concatenate(tcol) if tcol else np.zeros((0, 3)))

    def _draw(self):
        from .view3d import colored_mesh_entity, lines_entity, qmatrix
        view = self.studio.view
        segs, cols, tris, tcol = self.overlay()
        ents = []
        W = self.studio._scene_work()
        if len(segs):
            e, tf = lines_entity(view.root, segs * 1e-3, cols)
            tf.setMatrix(qmatrix(W))
            ents.append(e)
        if len(tris):
            e, tf = colored_mesh_entity(view.root, tris * 1e-3, tcol)
            tf.setMatrix(qmatrix(W))
            ents.append(e)
        view._replace("selection", ents)
