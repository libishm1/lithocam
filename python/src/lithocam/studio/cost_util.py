# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Shared parts of the cost panels (studio.time_ui, studio.problems_ui, studio.ready_ui): plain-language formats,
the jump to a step, a point of the path or a place in the 3D view, and the refresh watch. The look (colour roles,
state marks, row cards) is in studio.cost_look.

The panels are written against the attributes the main window (studio.app.Studio) has today. They are listed in
WINDOW_ATTRIBUTES; `missing_attributes(window)` names the ones a window lacks.

Jumps reuse the window's own selection and camera functions: the work tree's current item (which fills Properties),
the simulation bar (which moves the robot and the table to a sample) and CellWindow.view with a bounding box (which
frames the camera).
"""
from __future__ import annotations

from typing import Callable, List, Optional, Sequence

import numpy as np
from PySide6.QtCore import QObject, Qt, QTimer
from PySide6.QtWidgets import QTreeWidgetItemIterator

from . import program

# attributes of studio.app.Studio the three panels read or call
WINDOW_ATTRIBUTES = (
    "station", "expansion", "_expanded_prog", "stock_run", "step_feeds", "leftover", "robot", "gcode_machine",
    "_gen_busy", "_posted_key", "tree", "sim", "btn_play", "view", "bottom_tabs", "issues", "output",
    "leftover_legend", "collisions", "post_box", "props", "checklist", "modeller", "_checklist_go",
    "_tools", "_current_program", "_scene_work", "_simulate", "_post", "say", "addDockWidget")
# signals the panels connect to when the window has them (studio.panels adds them); without them the watch polls
WANTED_SIGNALS = ("generated", "selection_changed", "stock_changed", "station_changed", "posted")
WATCH_MS = 800


def missing_attributes(window) -> List[str]:
    return [a for a in WINDOW_ATTRIBUTES if not hasattr(window, a)]


# ---------------------------------------------------------------- plain-language numbers
def fmt_time(s: Optional[float]) -> str:
    """Seconds as a stone worker reads them: 45 s, 12 min 30 s, 2 h 05 min. None: "not known"."""
    if s is None:
        return "not known"
    s = float(s)
    if s < 0.05:
        return "0 s"
    if s < 60:
        return "{:.0f} s".format(s) if s >= 10 else "{:.1f} s".format(s)
    if s < 3600:
        m, r = divmod(int(round(s)), 60)
        return "{} min {:02d} s".format(m, r)
    h, r = divmod(int(round(s / 60.0)), 60)
    return "{} h {:02d} min".format(h, r)


def fmt_len(mm: Optional[float]) -> str:
    """A length in millimetres, the one length unit on screen, with thousands separators: 61,110 mm."""
    if mm is None:
        return "not known"
    return "{:,.0f} mm".format(float(mm))


def fmt_int(n) -> str:
    """A whole number with thousands separators."""
    return "{:,.0f}".format(float(n))


def fmt_vol(mm3: Optional[float]) -> str:
    """Removed stone in one unit, cm3, with thousands separators: 2,356 cm3, 4.2 cm3."""
    if mm3 is None:
        return "no stock run"
    cm3 = float(mm3) / 1000.0
    return "{:.1f} cm3".format(cm3) if cm3 < 10 else "{:,.0f} cm3".format(cm3)


# ---------------------------------------------------------------- the window's state
def tools_of(window) -> dict:
    f = getattr(window, "_tools", None)
    return f() if callable(f) else {}


def program_of(window):
    """The program the last Generate ran, else the one selected in the work tree."""
    p = getattr(window, "_expanded_prog", None)
    if p is None and callable(getattr(window, "_current_program", None)):
        try:
            p = window._current_program()
        except Exception:   # noqa: BLE001 - a window without programs
            p = None
    return p


def step_title(prog, i: Optional[int]) -> str:
    if i is None:
        return "Whole program"
    if prog is not None and 0 <= i < len(prog.steps):
        return "Step {}: {}".format(i + 1, prog.steps[i].title())
    return "Step {}".format(i + 1)


def sample_starts(expansion) -> np.ndarray:
    """Global index of the first sample of every segment (and the total count last)."""
    n = [len(s.q) for s in expansion.segments]
    return np.concatenate([[0], np.cumsum(n)]).astype(int)


def step_samples(expansion, step: int) -> Optional[tuple]:
    """(first, last) global sample of a program step, or None when it has none."""
    at = sample_starts(expansion)
    idx = [k for k, s in enumerate(expansion.segments) if s.step == step and len(s.q)]
    if not idx:
        return None
    return int(at[idx[0]]), int(at[idx[-1] + 1] - 1)


def sample_points(expansion, a: int, b: int) -> np.ndarray:
    """TCP positions (m, robot base frame) of the global samples a..b."""
    pts = [np.asarray(s.tcp, float).reshape(-1, 3) for s in expansion.segments if len(s.q)]
    if not pts:
        return np.zeros((0, 3))
    P = np.vstack(pts)
    return P[max(0, int(a)):int(b) + 1]


# ---------------------------------------------------------------- jumps
def select_step(window, step: Optional[int], prog=None) -> bool:
    """Select a program step in the work tree (Properties then shows it). False when the tree has no such item."""
    prog = prog or program_of(window)
    if step is None or prog is None or not 0 <= int(step) < len(prog.steps):
        return False
    want = prog.steps[int(step)]
    it = QTreeWidgetItemIterator(window.tree)
    while it.value() is not None:
        item = it.value()
        if item.data(0, Qt.UserRole) is want:
            window.tree.setCurrentItem(item)
            window.tree.scrollToItem(item)
            return True
        it += 1
    return False


def select_station(window) -> None:
    """The Station page (work frame, material, table, controller limits) in Properties."""
    window.tree.setCurrentItem(window.tree.topLevelItem(0))


def goto_sample(window, sample: int) -> None:
    """The simulation bar at a sample: playback stops, the robot and the table take the pose of that sample."""
    if getattr(window, "expansion", None) is None or not len(getattr(window, "sim_q", [])):
        return
    window.btn_play.setChecked(False)
    window.sim.setValue(int(min(max(sample, window.sim.minimum()), window.sim.maximum())))


def frame_points(window, pts_m: Sequence, pad_m: float = 0.08) -> bool:
    """Frame the 3D view on points (m, robot base frame), padded by `pad_m`: the camera keeps its viewing direction
    and backs off until the box's bounding sphere is whole in view (CellWindow.frame_box), so it is outside the box
    and outside every body inside it."""
    P = np.asarray(pts_m, dtype=float).reshape(-1, 3)
    if not len(P) or not np.isfinite(P).all():
        return False
    lo, hi = P.min(0) - pad_m, P.max(0) + pad_m
    window.view.win.view("keep", (lo, hi))
    return True


def jump(window, step: Optional[int] = None, sample: Optional[int] = None, span: Optional[tuple] = None,
         point_mm=None) -> dict:
    """Go to a place of the last result: select the step, put the simulation bar on the sample, frame the camera
    on the samples of `span` (first, last), else on the sample, else on `point_mm` (part frame, mm), else on the
    step's path. Returns what was done: {"step": bool, "sample": int or None, "framed": bool}."""
    ex = getattr(window, "expansion", None)
    done = {"step": select_step(window, step), "sample": None, "framed": False}
    if ex is not None and sample is None and span is not None:
        sample = int(span[0])
    if ex is not None and sample is not None:
        goto_sample(window, sample)
        done["sample"] = int(sample)
    pts = None
    pose = sample                                   # the sample whose robot pose is shown with the place
    if ex is not None and span is not None:
        pts = sample_points(ex, span[0], span[1])
    elif ex is not None and sample is not None:
        pts = sample_points(ex, sample, sample)
    elif point_mm is not None:
        W = window._scene_work()
        pts = (W[:3, :3] @ (np.asarray(point_mm, float).reshape(3) / 1000.0) + W[:3, 3])[None]
    elif ex is not None and step is not None:
        r = step_samples(ex, int(step))
        if r is not None:
            pts = sample_points(ex, r[0], r[1])
            pose = int(r[0])
            goto_sample(window, pose)               # the robot at the start of the step
            done["sample"] = pose
    if pts is not None and len(pts):
        body = robot_points(window, pose) if pose is not None else np.zeros((0, 3))
        done["framed"] = frame_points(window, np.vstack([pts, body]) if len(body) else pts,
                                      pad_m=ROBOT_PAD_M if len(body) else 0.08)
    return done


ROBOT_PAD_M = 0.2       # around the robot's joint origins: the links' own thickness, so the camera stays outside


def robot_points(window, sample: int) -> np.ndarray:
    """The robot's joint origins and its TCP (m, robot base frame) at a sample of the result on screen."""
    q = getattr(window, "sim_q", None)
    if q is None or not len(q):
        return np.zeros((0, 3))
    qi = q[int(min(max(sample, 0), len(q) - 1))]
    try:
        tf = window.robot.link_transforms(qi)
    except Exception:   # noqa: BLE001 - no robot model: the place alone
        return np.zeros((0, 3))
    return np.array([T[:3, 3] for T in tf.values()], dtype=float).reshape(-1, 3)


# ---------------------------------------------------------------- refresh watch
class Watch(QObject):
    """Calls the panels' refresh when the window's result changes. It connects to the window's signals named in
    WANTED_SIGNALS when they exist. Where none exists it compares a cheap fingerprint of the window's state on a
    timer (the identity of the expansion, the stock run and the leftover map, the posted key, the post dialect,
    whether a Generate runs, and whether the station still matches the plan)."""

    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.callbacks: List[Callable[[], None]] = []
        self.last = None
        self.signals = []
        for name in WANTED_SIGNALS:
            sig = getattr(window, name, None)
            if sig is not None and hasattr(sig, "connect"):
                sig.connect(self._kick)
                self.signals.append(name)
        for sig in (getattr(getattr(window, "post_box", None), "currentIndexChanged", None),
                    getattr(getattr(window, "props", None), "edited", None)):
            if sig is not None:
                sig.connect(self._kick)
        self.timer = QTimer(self)
        self.timer.setInterval(WATCH_MS)
        self.timer.timeout.connect(self.tick)
        self.timer.start()

    def _kick(self, *_a):
        QTimer.singleShot(0, self.tick)

    def fingerprint(self):
        w = self.window
        ex = getattr(w, "expansion", None)
        fresh = None
        prog = getattr(w, "_expanded_prog", None)
        if ex is not None and prog is not None and ex.key:
            try:
                fresh = ex.key == program.station_key(w.station, prog, bool(ex.collisions))
            except Exception:   # noqa: BLE001 - a station that does not serialise: the panels say so themselves
                fresh = None
        box = getattr(w, "post_box", None)
        lw = getattr(w, "checklist", None)
        steps = tuple(lw.item(k).text() for k in range(lw.count())) if lw is not None else ()
        st = getattr(w, "station", None)
        # the programs, a Generate that made nothing and the cell data that can refuse Post: a panel that lists
        # refusals (studio.problems_ui) is told when any of them changes (audit 2026-12-06, S1)
        held = (tuple(id(p) for p in (getattr(st, "programs", None) or [])), id(getattr(w, "_gen_failed", None)),
                repr(getattr(st, "cable_allowance", None)), repr(getattr(st, "controller", None)))
        return (steps, id(ex), id(getattr(w, "stock_run", None)), id(getattr(w, "leftover", None)),
                id(getattr(w, "process_report", None)), len(getattr(w, "step_feeds", {}) or {}),
                getattr(w, "_posted_key", None), box.currentData() if box is not None else None,
                getattr(w, "_gen_busy", None) is None, fresh, held)

    def tick(self):
        try:
            fp = self.fingerprint()
        except RuntimeError:            # the window is being deleted
            self.timer.stop()
            return
        if fp == self.last:
            return
        self.last = fp
        for cb in list(self.callbacks):
            cb()


def watch(window, callback: Callable[[], None]) -> Watch:
    """Register a panel's refresh with the window's one Watch."""
    w = getattr(window, "_cost_watch", None)
    if w is None:
        w = Watch(window)
        window._cost_watch = w
    w.callbacks.append(callback)
    return w
