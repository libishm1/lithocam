# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Blank menu of the studio: a scanned block as the stock (lithocam.scanblank, docs/SCANNED_BLANK.md).

Load a scan of the block (mesh or cloud: LAS, E57, PLY, XYZ, ...), clean it and make it solid; fit the design inside
it (up kept, or any orientation); show the blank and the margin map (design vertices coloured by their clearance to
the blank surface: red below the tolerance, white near it, blue with room); use the fitted blank as the stock (the
stock box becomes the blank's box in the part frame and the blank is written as an STL for the statue roughing step).
The fit moves the blank onto the design, so the programs keep their frame. Joint and vein planes are given through
the API (Session.fit_blank(planes=...)).
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFileDialog, QMenu, QToolButton

from .. import scanblank, scanreg
from . import theme
from .view3d import mesh_entity, points_entity, qmatrix

FILTER = "Scans (*.las *.e57 *.ply *.xyz *.pts *.csv *.txt *.stl *.obj *.glb)"


class BlankTools:
    def __init__(self, studio, toolbar):
        self.st = studio
        self.blank: Optional[scanblank.Blank] = None
        self.fit: Optional[scanblank.FitResult] = None
        self.T = None                                      # blank -> part frame
        self.cell = 5.0
        b = QToolButton()
        b.setText("Blank")
        b.setToolTip("A scanned block as the stock: load, clean, fit the design inside, use as stock")
        b.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
        b.setPopupMode(QToolButton.InstantPopup)
        from .app import glyph_icon
        b.setIcon(glyph_icon("Bk", theme.c("badge_part"), 22))
        m = QMenu(b)
        m.addAction("Load scanned blank ...", self.load_dialog)
        m.addSeparator()
        m.addAction("Fit the design inside (keep up)", lambda: self.run_fit((0.0, 0.0, 1.0)))
        m.addAction("Fit the design inside (any orientation)", lambda: self.run_fit(None))
        m.addAction("Show margin map", self.show_margin)
        m.addAction("Use the fitted blank as stock ...", self.use_dialog)
        m.addAction("Hide blank", self.hide)
        b.setMenu(m)
        toolbar.addWidget(b)

    # ---------------------------------------------------------------- actions
    def load(self, path, cell: float = 5.0, voxel: float = 0.0) -> bool:
        self.st.say("Blank: reading {} (large clouds take a while) ...".format(Path(path).name))
        try:
            self.blank = scanblank.load_blank(path, cell, voxel or cell / 2)
        except (OSError, ValueError) as e:
            self.st.say("Blank: {}".format(e))
            return False
        self.cell, self.fit, self.T = cell, None, None
        i = self.blank.info
        self.st.say("Blank {}: {} on a {:g} mm grid, {:.2f} dm3; cleaning {}. Fit the design next (Blank menu)."
                    .format(Path(path).name, i.get("source"), cell, i.get("volume_mm3", 0) / 1e6, i.get("cleaning")))
        self.draw(np.eye(4))
        return True

    def run_fit(self, up) -> bool:
        tris = self.st.part_tris
        if self.blank is None or tris is None:
            self.st.say("Fit: load the part and a scanned blank first")
            return False
        V = np.unique(np.asarray(tris, float).reshape(-1, 3), axis=0)
        self.fit = scanblank.fit(V, self.blank, up)
        self.T = np.linalg.inv(self.fit.T)
        r = self.fit.report()
        self.st.say("Fit: {} margin {:.1f} mm (5th percentile {:.1f} mm), {} starts, {} evaluations{}".format(
            "fits," if r["fits"] else "DOES NOT FIT,", r["margin_mm"], r["margin_p5_mm"], r["starts"],
            r["evaluations"], "" if up is None else "; up kept"))
        self.draw(self.T)
        self.show_margin()
        return True

    def use(self, stl_path) -> bool:
        if self.T is None:
            self.st.say("Use as stock: fit the design first")
            return False
        V, F = self.blank.transformed_mesh(self.T)
        lo, hi = V.min(0), V.max(0)
        self.st.station.stock = dict(xmin=float(lo[0]), xmax=float(hi[0]), ymin=float(lo[1]), ymax=float(hi[1]),
                                     zmin=float(lo[2]), zmax=float(hi[2]))
        if stl_path:
            import struct
            T = V[F]
            with open(stl_path, "wb") as f:
                f.write(b"lithocam scanned blank in the part frame".ljust(80, b" ") + struct.pack("<I", len(T)))
                for t in T:
                    n = np.cross(t[1] - t[0], t[2] - t[0])
                    f.write(struct.pack("<12fH", *(n / (np.linalg.norm(n) or 1.0)), *t.ravel(), 0))
        self.st.say("Stock = the fitted blank's box {}; blank STL {} (statue roughing 'blank' parameter)".format(
            {k: round(v, 1) for k, v in self.st.station.stock.items()}, stl_path or "not written"))
        if hasattr(self.st, "_refresh_scene"):
            self.st._refresh_scene()
        return True

    # ---------------------------------------------------------------- drawing
    def draw(self, T):
        V, F = self.blank.transformed_mesh(T)
        from PySide6.Qt3DCore import Qt3DCore
        view = self.st.view
        e = Qt3DCore.QEntity(view.root)
        tf = Qt3DCore.QTransform(e)
        e.addComponent(tf)
        tf.setMatrix(qmatrix(self.st._scene_work()))
        mesh_entity(e, V[F] * 1e-3, theme.rgb("scene_blank"))
        view._replace("blank", [e])

    def show_margin(self):
        if self.fit is None:
            self.st.say("Margin map: fit the design first")
            return
        V = np.unique(np.asarray(self.st.part_tris, float).reshape(-1, 3), axis=0)
        tol = max(self.cell, 1.0)
        C = scanreg.colors(-self.fit.margin + tol, tol, max(float(np.ptp(self.fit.margin)), tol))
        e, tf = points_entity(self.st.view.root, V * 1e-3, 0.8 * C, size=4.0)
        tf.setMatrix(qmatrix(self.st._scene_work()))
        self.st.view._replace("blank_margin", [e])

    def hide(self):
        for k in ("blank", "blank_margin"):
            self.st.view._replace(k, [])

    # ---------------------------------------------------------------- dialogs
    def load_dialog(self):
        fn, _ = QFileDialog.getOpenFileName(self.st, "Load scanned blank (mm; E57 in metres)", "", FILTER)
        if fn:
            self.load(fn)

    def use_dialog(self):
        fn, _ = QFileDialog.getSaveFileName(self.st, "Write the blank in the part frame", "blank.stl", "STL (*.stl)")
        self.use(fn or None)
