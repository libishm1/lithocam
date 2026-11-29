# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
# Ported from Frahan StonePack (same author), relicensed under Apache-2.0 by the author.
"""Scan menu of the studio: load a scan, register it on the design and compare design, milled and scan.

Surfaces live in the work frame in mm (lithocam.scanreg). The milled surface is a Z-map run (.npz) loaded here or
the final voxel stock of the studio's stock run. Deviation maps colour the result surface: blue below, white within
the tolerance, red above (the legend sits on the simulation bar). Point pairs are picked in the 3D view: a scan
point, then the matching design point, three or more times; Align with picked pairs runs Kabsch and then ICP.
Numbers go to the log; Save report writes Markdown and JSON (lithocam.scanreg.write_report).
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from PySide6.Qt3DCore import Qt3DCore
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QImage, QPixmap
from PySide6.QtWidgets import (QApplication, QDoubleSpinBox, QFileDialog, QLabel, QMenu, QToolButton)

from .. import scanreg
from . import theme
from .view3d import lines_entity, mesh_entity, points_entity, qmatrix

FILTER = "Scans (*.stl *.obj *.ply *.glb *.xyz *.pts *.csv *.txt)"
PAIRS = ("scan vs design", "milled vs design", "scan vs milled")


class ScanTools:
    def __init__(self, studio, toolbar):
        self.st = studio
        self.scan: Optional[scanreg.Surface] = None      # as read, scan coordinates
        self.T = np.eye(4)                                # scan -> work frame (mm)
        self.milled: Optional[scanreg.Surface] = None
        self._design = None                               # (part triangles, Surface)
        self.registration: Optional[scanreg.Registration] = None
        self.results: Dict[str, Dict[str, object]] = {}
        self.pairs: List[tuple] = []                      # (scan point in scan coordinates, design point)
        self._pending = None
        self.shown = None
        b = QToolButton()
        b.setText("Scan")
        b.setToolTip("Load a scan, register it on the design, compare design, milled and scan")
        b.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
        b.setPopupMode(QToolButton.InstantPopup)
        from .app import glyph_icon
        b.setIcon(glyph_icon("Sc", theme.c("badge_scan"), 22))
        m = QMenu(b)
        m.addAction("Load scan ...", self.load_scan_dialog)
        m.addAction("Load milled Z-map run (.npz) ...", self.load_milled_dialog)
        m.addAction("Use the cut stock as milled", self.use_stock_run)
        m.addSeparator()
        m.addAction("Align: automatic (coarse + ICP)", lambda: self.align("auto"))
        self.act_pick = m.addAction("Pick point pairs (scan, then design)")
        self.act_pick.setCheckable(True)
        self.act_pick.toggled.connect(self.pick_mode)
        m.addAction("Align with picked pairs (Kabsch + ICP)", lambda: self.align("pairs"))
        m.addAction("Clear picked pairs", self.clear_pairs)
        m.addSeparator()
        for name in PAIRS:
            m.addAction("Compare: " + name, lambda *_, n=name: self.compare(n))
        m.addAction("Hide deviation maps", self.hide_maps)
        m.addAction("Save report ...", self.save_report_dialog)
        b.setMenu(m)
        toolbar.addWidget(b)
        self.tol = QDoubleSpinBox()
        self.tol.setDecimals(3)
        self.tol.setRange(0.001, 100.0)
        self.tol.setSingleStep(0.05)
        self.tol.setValue(0.1)
        self.tol.setSuffix(" mm")
        self.tol.setPrefix("tol +-")
        self.tol.setToolTip("Deviation-map tolerance: white within +-tol, red above, blue below")
        self.tol.valueChanged.connect(lambda *_: self.recolour())
        toolbar.addWidget(self.tol)
        self.legend = QLabel()
        self.legend.setVisible(False)
        try:                                              # on the simulation bar under the 3D view
            studio.sim_label.parentWidget().layout().itemAt(1).layout().addWidget(self.legend)
        except AttributeError:
            pass

    # ---------------------------------------------------------------- surfaces
    def design(self) -> Optional[scanreg.Surface]:
        tris = self.st.part_tris
        if tris is None:
            return None
        if self._design is None or self._design[0] is not tris:
            self._design = (tris, scanreg.mesh_surface(tris, name="design"))
        return self._design[1]

    def surface(self, which: str) -> Optional[scanreg.Surface]:
        if which == "design":
            return self.design()
        if which == "milled":
            return self.milled
        return None if self.scan is None else self.scan.transformed(self.T)

    def load_scan(self, path) -> bool:
        try:
            self.scan = scanreg.load_surface(path)
        except (OSError, ValueError) as e:
            self.st.say("Scan: {}".format(e))
            return False
        self.T = np.eye(4)
        self.registration = None
        self.results.pop("scan vs design", None)
        self.results.pop("scan vs milled", None)
        s = self.scan.summary()
        self.st.say("Scan {}: {} {} samples ({} engine); box {} .. {} mm. Align it next (Scan menu).".format(
            s["name"], s["samples"], s["kind"], scanreg.engine(), s["bbox_min"], s["bbox_max"]))
        self.show("scan", None)
        return True

    def load_milled(self, path, step: int = -1) -> bool:
        try:
            self.milled = scanreg.zmap_surface(path, step)
        except (OSError, ValueError, KeyError, IndexError) as e:
            self.st.say("Milled run: {}".format(e))
            return False
        self.st.say("Milled: {} ({} samples)".format(self.milled.name, len(self.milled.points)))
        return True

    def use_stock_run(self):
        run = getattr(self.st, "stock_run", None)
        if run is None:
            self.st.say("No cut stock: switch Stock on and generate first, or load a Z-map run")
            return
        _, V, F = run.frames[-1]
        self.milled = scanreg.mesh_surface(V=V, F=F, name="milled (voxel stock {:g} mm)".format(run.cell))
        self.st.say("Milled: the final voxel stock ({} samples)".format(len(self.milled.points)))

    def load_scan_dialog(self):
        fn, _ = QFileDialog.getOpenFileName(self.st, "Load scan (mm)", "", FILTER)
        if fn:
            self.load_scan(fn)

    def load_milled_dialog(self):
        fn, _ = QFileDialog.getOpenFileName(self.st, "Load milled Z-map run", "", "Z-map run (*.npz)")
        if fn:
            self.load_milled(fn)

    # ---------------------------------------------------------------- registration
    def align(self, method: str) -> bool:
        D = self.design()
        if self.scan is None or D is None:
            self.st.say("Align: load the part and a scan first")
            return False
        if method == "pairs" and len(self.pairs) < 3:
            self.st.say("Align: pick 3 or more pairs first ({} so far)".format(len(self.pairs)))
            return False
        self.st.say("Aligning the scan ({}) ...".format(method))
        QApplication.setOverrideCursor(Qt.WaitCursor)
        QApplication.processEvents()
        try:
            r = scanreg.register(self.scan, D, method, self.pairs if method == "pairs" else None)
        except ValueError as e:
            self.st.say("Align failed: {}".format(e))
            return False
        finally:
            QApplication.restoreOverrideCursor()
        self.T, self.registration = r.T, r
        self.st.say("Aligned ({}, {}): rotation {:.4f} deg, translation {:.4f} mm; trimmed RMS {:.4f} -> {:.4f} mm, "
                    "{} iterations{}{}".format(method, r.engine, r.rotation_deg, r.translation, r.rms_before,
                                               r.rms_after, r.iterations, "" if r.converged else " (not converged)",
                                               "; picked pairs RMS {:.3f} mm".format(r.pairs_rms)
                                               if r.pairs_rms == r.pairs_rms else ""))
        if r.diagnostics:
            self.st.say("  " + r.diagnostics.strip())
        self.results.pop("scan vs design", None)
        self.results.pop("scan vs milled", None)
        self.show("scan", None)
        return True

    # point pairs
    def pick_mode(self, on: bool):
        win = self.st.view.win
        win.on_click = self._clicked if on else None
        if on:
            self._pending = None
            self.st.say("Pick pairs: click a scan point, then the same point on the design ({} so far)".format(
                len(self.pairs)))

    def clear_pairs(self):
        self.pairs, self._pending = [], None
        self.st.view._replace("scan_picks", [])
        self.st.say("Picked pairs cleared")

    def _clicked(self, px: float, py: float):
        target = "scan" if self._pending is None else "design"
        S = self.surface(target)
        if S is None:
            self.st.say("Pick: no {} loaded".format(target))
            return
        p = self.pick(S.points, px, py)
        if p is None:
            self.st.say("Pick: nothing on the {} under the mouse; try again".format(target))
            return
        if target == "scan":
            self._pending = (np.linalg.inv(self.T) @ np.r_[p, 1.0])[:3]
            self.st.say("Pick: scan point {} mm; now the design point".format(np.round(p, 2).tolist()))
        else:
            self.pairs.append((self._pending, p))
            self._pending = None
            self.st.say("Pick: pair {} done ({} mm on the design){}".format(
                len(self.pairs), np.round(p, 2).tolist(), "; Align with picked pairs when ready"
                if len(self.pairs) >= 3 else ""))
        self._draw_picks()

    def pick(self, P_mm: np.ndarray, px: float, py: float, radius_px: float = 6.0) -> Optional[np.ndarray]:
        """The front-most sample within radius_px of the mouse ray (work frame mm)."""
        cam = self.st.view.win.camera_model()
        o, d = cam.ray(px, py)
        W = self.st._scene_work()
        Wi = np.linalg.inv(W)
        o = (Wi[:3, :3] @ o + Wi[:3, 3]) * 1000.0
        d = Wi[:3, :3] @ d
        v = P_mm - o
        t = v @ d
        perp = np.linalg.norm(v - t[:, None] * d[None], axis=1)
        tol = radius_px * 2.0 * np.maximum(t, 1.0) * math.tan(math.radians(cam.fov_y_deg) / 2) / max(cam.height, 1)
        ok = (perp <= tol) & (t > 0)
        if not ok.any():
            return None
        i = np.flatnonzero(ok)[np.argmin(t[ok])]
        return P_mm[i].copy()

    def _draw_picks(self):
        segs, cols = [], []
        s = 4.0
        for k, (a, b) in enumerate(self.pairs + ([(self._pending, None)] if self._pending is not None else [])):
            for p, c in (((self.T @ np.r_[a, 1.0])[:3], theme.rgb("scan_pick_design")), (b, theme.rgb("scan_pick_scan"))):
                if p is None:
                    continue
                for ax in np.eye(3):
                    segs.append([p - s * ax, p + s * ax])
                    cols.append(c)
        if not segs:
            self.st.view._replace("scan_picks", [])
            return
        e, tf = lines_entity(self.st.view.root, np.asarray(segs) * 1e-3, np.asarray(cols))
        tf.setMatrix(qmatrix(self.st._scene_work()))
        self.st.view._replace("scan_picks", [e])

    # ---------------------------------------------------------------- comparison
    def compare(self, name: str) -> Optional[Dict[str, object]]:
        a, b = {"scan vs design": ("scan", "design"), "milled vs design": ("milled", "design"),
                "scan vs milled": ("scan", "milled")}[name]
        A, B = self.surface(a), self.surface(b)
        missing = [n for n, s in ((a, A), (b, B)) if s is None]
        if missing:
            self.st.say("Compare {}: no {} (load it from the Scan menu)".format(name, " and ".join(missing)))
            return None
        if a == "scan" and self.registration is None:
            self.st.say("Compare {}: the scan is not aligned; comparing it where it is".format(name))
        QApplication.setOverrideCursor(Qt.WaitCursor)
        QApplication.processEvents()
        try:
            res = scanreg.compare(A, B, self.tol.value())
        finally:
            QApplication.restoreOverrideCursor()
        self.results[name] = res
        self.st.say(self.text(name, res))
        self.show(a, res, b)
        return res

    @staticmethod
    def text(name: str, res: Dict[str, object]) -> str:
        f, r = res["result_to_reference"], res["reference_to_result"]
        return ("Compare {} ({} engine, tol +-{:g} mm): Hausdorff {:.4f} mm | {} -> {}: mean {:.4f}, RMS {:.4f}, "
                "p95 {:.4f}, p99 {:.4f}, max above {:.4f}, max below {:.4f} mm | back: max {:.4f}, RMS {:.4f} mm "
                "({} reference samples outside the cover) | {:.1%} of the result within tolerance").format(
            name, res["engine"], res["tolerance"], res["hausdorff"], res["result"], res["reference"], f["mean"],
            f["rms"], f["p95"], f["p99"], f["max_above"], f["max_below"], r.get("max", float("nan")),
            r.get("rms", float("nan")), res["reference_samples_outside_cover"], res["within_tolerance"])

    def scale(self) -> float:
        """Colour scale: full red or blue at the 99.5th percentile of |deviation| (at least 3 x tolerance)."""
        tol = self.tol.value()
        if self.shown is None:
            return 3.0 * tol
        s = np.abs(np.asarray(self.shown[2], float))
        s = s[np.isfinite(s)]
        return max(3.0 * tol, float(np.percentile(s, 99.5)) if len(s) else 0.0)

    def show(self, which: str, res: Optional[Dict[str, object]], reference: str = ""):
        """Draw `which` (scan or milled) plain, or the deviation map of `res`: on the result when it is a mesh, else
        (a point cloud scan) on the reference mesh, coloured by the reference-to-result values (+ = result above;
        grey where the scan does not cover the reference)."""
        S = self.surface(which)
        view = self.st.view
        if S is None:
            return
        key, values = which, None
        if res is not None:
            values = res["_signed_result"]
            if S.F is None and reference and self.surface(reference) is not None \
                    and self.surface(reference).F is not None:
                S, key, values = self.surface(reference), "map_" + reference, res["_signed_reference"]
            self.shown = (which, res, values, reference)
        if S.F is None:                           # a cloud with nothing to map onto: coloured points
            C = (np.tile([0.55, 0.75, 0.95], (len(S.V), 1)) if values is None else
                 scanreg.display_colors(S, values, self.tol.value(), self.scale()))
            e, tf = points_entity(view.root, S.V * 1e-3, 0.42 * C, size=3.0)
            tf.setMatrix(qmatrix(self.st._scene_work()))
        else:
            # one Phong mesh per colour step (the per-vertex-colour material washes the relief out to white): a
            # triangle takes the colour of the mean of its corner values
            e = Qt3DCore.QEntity(view.root)
            tf = Qt3DCore.QTransform(e)
            e.addComponent(tf)
            tf.setMatrix(qmatrix(self.st._scene_work()))
            if values is None:
                groups = {(0.55, 0.75, 0.95) if which == "scan" else (0.8, 0.7, 0.55): np.arange(len(S.F))}
            else:
                vid = S.vidx if S.vidx is not None else np.arange(len(S.points))
                v = np.where(vid >= 0, np.asarray(values, float)[np.maximum(vid, 0)], np.nan)[S.F]
                ok = np.isfinite(v)
                vt = np.where(ok.any(1), np.where(ok, v, 0.0).sum(1) / np.maximum(ok.sum(1), 1), np.nan)
                C = np.round(scanreg.colors(vt, self.tol.value(), self.scale()) * 16) / 16
                keys, inv = np.unique(C, axis=0, return_inverse=True)
                groups = {tuple(k): np.flatnonzero(inv.ravel() == i) for i, k in enumerate(keys)}
            for rgb, idx in groups.items():
                mesh_entity(e, S.V[S.F[idx]] * 1e-3, tuple(0.7 * np.asarray(rgb)))   # lit white stays below 1
        for k in ("scan", "milled", "map_design", "map_milled"):
            if k != key:
                view._replace(k, [])
        view._replace(key, [e])
        if res is not None:
            view.show_part(False)                 # the map lies on the design: it would z-fight
            view.show_path(False)
            self._legend()

    def recolour(self):
        if self.shown is not None:
            which, res, _, ref = self.shown
            self.show(which, res, ref)

    def hide_maps(self):
        for k in ("scan", "milled", "map_design", "map_milled", "scan_picks"):
            self.st.view._replace(k, [])
        self.shown = None
        self.legend.setVisible(False)
        self.st.view.show_part(True)
        self.st.view.show_path(True)

    def _legend(self):
        tol, s = self.tol.value(), self.scale()
        w, h = 220, 14
        vals = np.linspace(-s, s, w)
        rgb = (scanreg.colors(vals, tol, s) * 255).astype(np.uint8)
        img = QImage(w, h, QImage.Format_RGB32)
        for x in range(w):
            c = QColor(int(rgb[x, 0]), int(rgb[x, 1]), int(rgb[x, 2])).rgb()
            for y in range(h):
                img.setPixel(x, y, c)
        self.legend.setPixmap(QPixmap.fromImage(img))
        self.legend.setToolTip(scanreg.legend_text(tol, s))
        self.legend.setVisible(True)
        self.legend_text = "-{:.2g} mm  [{}]  +{:.2g} mm  (white +-{:g})".format(s, "blue..white..red", s, tol)
        self.st.statusBar().showMessage(scanreg.legend_text(tol, s), 15000)

    # ---------------------------------------------------------------- report
    def save_report(self, path) -> Optional[str]:
        if not self.results:
            self.st.say("Report: compare something first")
            return None
        notes = ["Deviation maps: blue below, white within +-{:g} mm, red above (+ = result above the reference)."
                 .format(self.tol.value())]
        if self.scan is not None:
            notes.append("Scan: {}".format(self.scan.source or self.scan.name))
        if self.milled is not None:
            notes.append("Milled: {}".format(self.milled.name))
        md, js = scanreg.write_report(path, "Scan comparison", self.results, self.registration, notes)
        self.st.say("Report written: {} and {}".format(md, js))
        return md

    def save_report_dialog(self):
        fn, _ = QFileDialog.getSaveFileName(self.st, "Save comparison report", "scan_compare.md", "Markdown (*.md)")
        if fn:
            self.save_report(fn)

    # ---------------------------------------------------------------- batch capture (docs, demo)
    def frame_result(self, which: str = "scan", window=None, pitch_deg: float = 62.0):
        """Camera on the result surface, or on window = (xmin, xmax, ymin, ymax) mm of it."""
        S = self.surface(which) or self.design()
        if S is None:
            return
        P = S.points
        if window is not None:
            x0, x1, y0, y1 = window
            P = P[(P[:, 0] >= x0) & (P[:, 0] <= x1) & (P[:, 1] >= y0) & (P[:, 1] <= y1)]
            if not len(P):
                P = S.points
        W = self.st._scene_work()
        lo, hi = P.min(0), P.max(0)
        c = W[:3, :3] @ ((lo + hi) / 2000.0) + W[:3, 3]
        win = self.st.view.win
        win.center = c
        win.dist = max(0.05, 1.25 * float(np.linalg.norm(hi - lo)) / 1000.0)
        win.yaw, win.pitch = math.radians(-90), math.radians(pitch_deg)
        win.update_camera()
