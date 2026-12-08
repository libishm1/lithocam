# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The progress panel of the studio: what a long operation is doing, how far it is, and how to stop it.

    ProgressModel   the state of one operation, from its progress events (no widgets; tests drive it with a clock)
    ProgressPanel   the widget: operation name, a bar of steps done, the current step, the stage inside the step
                    with a bar (a busy bar when no count is known), elapsed time, a time left when measured data
                    supports one, Cancel, and a one-line summary at the end that stays until dismissed
    StartupSplash   a small window with a status line, shown from the first moment of start-up

Events are studio.progress_events.ProgressEvent; a plain string, a dict or the old (i, n, title) tuple are accepted
as well (progress_events.as_event). The panel repaints from a timer (REFRESH_MS, 10 times a second at most), however
many events arrive.

Time left. It is shown only from measured data, and the text says which: the stored duration of the same steps
from their last complete run (progress_events.DurationStore), or the rate of the current counted stage of this run.
Without either the panel says that there is no estimate yet. A percentage is never invented: a stage without a
count shows a busy bar.
"""
from __future__ import annotations

import sys
import time
from typing import Callable, Dict, List, Optional, Tuple

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (QApplication, QFrame, QHBoxLayout, QLabel, QProgressBar, QPushButton, QSizePolicy,
                               QVBoxLayout, QWidget)

from .progress_events import (TIER_WORDS, UNITS, DurationStore, ProgressEvent, as_event, default_store,
                              stage_label)

REFRESH_MS = 100           # the panel repaints at most this often
RATE_MIN_S = 2.0           # a rate estimate needs this long in the counted stage ...
RATE_MIN_COUNT = 5         # ... and this many items done since the first count


def fit_words(fm, text: str, width: int) -> str:
    """The words of `text` that fit `width` px: the whole text, else the longest run of whole sentences or clauses,
    else of whole words. Never a word cut in two and no "..." (the label's tooltip holds the whole text; UI journeys
    D9, 2026-12-05: "Failed after 2 s. Nothing ch...")."""
    import re
    if width <= 20 or fm.horizontalAdvance(text) <= width:
        return text
    for sep in (". ", "; ", ": ", ", ", " ("):
        for m in reversed(list(re.finditer(re.escape(sep), text))):
            t = text[:m.start() + (1 if sep == ". " else 0)].rstrip()
            if t and fm.horizontalAdvance(t) <= width:
                return t
    words = text.split(" ")
    out = words[0]
    for wd in words[1:]:
        if fm.horizontalAdvance(out + " " + wd) > width:
            break
        out += " " + wd
    return out


def fmt_duration(seconds: float) -> str:
    """12 s, 2 min 05 s, 1 h 04 min."""
    s = int(max(0.0, float(seconds)) + 0.5)
    if s < 60:
        return "{} s".format(s)
    if s < 3600:
        return "{} min {:02d} s".format(s // 60, s % 60)
    return "{} h {:02d} min".format(s // 3600, (s % 3600) // 60)


def fmt_count(n: int) -> str:
    return "{:,}".format(int(n))


def offscreen_guard(env=None, platform: Optional[str] = None) -> bool:
    """Windows with QT_QPA_PLATFORM=offscreen: Qt3D's OpenGL and RHI renderers have no context on the offscreen
    platform plug-in and the process dies with an access violation in the Qt main loop a few seconds after the 3D
    window is exposed (measured 2026-11-21: with the jog check off as well; alive with the 3D window hidden or with
    the null RHI back end). So the 3D view gets the null renderer there: nothing is drawn, the window lives. Set
    before the QApplication is made; variables the user set are kept. Returns True when it set them. (It lives here
    because the start-up splash makes the QApplication before studio.app is imported; studio.app re-exports it.)"""
    import os
    env = os.environ if env is None else env
    if (platform or sys.platform) != "win32" or env.get("QT_QPA_PLATFORM", "") != "offscreen":
        return False
    if env.get("QT3D_RENDERER") or env.get("QSG_RHI_BACKEND"):
        return False
    env["QT3D_RENDERER"] = "rhi"
    env["QSG_RHI_BACKEND"] = "null"
    return True


# ---------------------------------------------------------------- model
class ProgressModel:
    """One operation. States: running, cancelling (Cancel pressed, the operation has not stopped yet), cancelled,
    finished, failed. Events that arrive after the operation ended are ignored. A state is shown as a mark and a
    word (state_text), never as a colour alone."""

    RUNNING, CANCELLING, CANCELLED, FINISHED, FAILED = "running", "cancelling", "cancelled", "finished", "failed"
    STATE_WORDS = {RUNNING: "Running", CANCELLING: "Stopping", CANCELLED: "Cancelled", FINISHED: "Finished",
                   FAILED: "Failed"}
    STATE_MARKS = {RUNNING: "\u25b8", CANCELLING: "\u25b8", CANCELLED: "\u2013", FINISHED: "\u2714",
                   FAILED: "\u2718"}
    CHECK_MARK = "!"                # a finished operation that left something to look at

    def __init__(self, operation: str, steps: int = 0, step_keys: Optional[List[str]] = None,
                 store: Optional[DurationStore] = None, clock=time.monotonic, on_cancel: Optional[Callable] = None,
                 token: str = "", keep_summary: bool = True):
        self.operation, self.token = str(operation), str(token)
        self.steps = int(steps)
        self.step_keys = list(step_keys) if step_keys else []
        self.store, self.clock, self.on_cancel = store, clock, on_cancel
        self.keep_summary = bool(keep_summary)
        self.state = self.RUNNING
        self.step: Optional[int] = None          # zero based
        self.title = ""
        self.stage = ""
        self.done: Optional[int] = None
        self.total: Optional[int] = None
        self.text = ""
        self.extra: Dict[str, object] = {}
        self.summary = ""
        self.check = 0                           # how many things the finished operation left to look at
        self.on_show: Optional[Callable] = None  # what "Show problems" opens
        self.t0 = self.clock()
        self.t_end: Optional[float] = None
        self._step_t0 = self.t0
        self._count0: Optional[Tuple[float, int]] = None     # (time, done) of the first count of the stage
        self.step_seconds: Dict[int, float] = {}             # measured in this run, per finished step
        self.version = 0                                     # bumps on every change the panel must show
        self.events = 0
        self.ignored = 0                                     # events that arrived after the end

    # ---- input
    def active(self) -> bool:
        return self.state in (self.RUNNING, self.CANCELLING)

    def handle(self, ev) -> bool:
        """Take one event (anything progress_events.as_event accepts). False when it was ignored."""
        if not self.active():
            self.ignored += 1
            return False
        ev = as_event(ev)
        self.events += 1
        now = self.clock()
        if ev.kind == "step" and ev.step is not None:
            if ev.step != self.step:
                self._close_step(now)
                self.step, self._step_t0 = int(ev.step), now
                self.stage, self.done, self.total, self.extra, self._count0 = "", None, None, {}, None
                self.text = ""
            if ev.steps:
                self.steps = int(ev.steps)
            self.title = ev.title
        elif ev.kind == "stage":
            if ev.stage != self.stage:
                self.stage, self._count0 = ev.stage, None
            self.done, self.total = ev.done, ev.total
            if ev.done is not None and self._count0 is None:
                self._count0 = (now, int(ev.done))
            self.extra = dict(ev.extra)
            if ev.text:
                self.text = ev.text
        else:
            self.text = ev.text
        self.version += 1
        return True

    def _close_step(self, now: float) -> None:
        if self.step is not None:
            self.step_seconds[self.step] = now - self._step_t0

    def request_cancel(self) -> bool:
        """Cancel pressed: the operation is told (on_cancel) and the state reads Cancelling until it stops."""
        if self.state != self.RUNNING or self.on_cancel is None:
            return False
        self.state = self.CANCELLING
        self.version += 1
        try:
            self.on_cancel()
        except Exception:   # noqa: BLE001 - the panel never raises into the event loop
            pass
        return True

    def _end(self, state: str, summary: str) -> None:
        if not self.active():
            return
        self.t_end = self.clock()
        self.state, self.summary = state, summary
        self.version += 1

    def state_text(self) -> str:
        """The state as a mark and a word: "Running", "Stopping", "Cancelled", "Finished", "Finished, 3 to
        check", "Failed"."""
        if self.state == self.FINISHED and self.check:
            return "{} Finished, {} to check".format(self.CHECK_MARK, fmt_count(self.check))
        return "{} {}".format(self.STATE_MARKS[self.state], self.STATE_WORDS[self.state])

    def finish(self, facts: Optional[List[str]] = None, check: int = 0, on_show: Optional[Callable] = None,
               summary: Optional[str] = None) -> None:
        """The operation ended with a result. `facts`: short phrases for the summary line ("6 steps", "2 moves
        between cuts refused"): the time, the first fact, then the others. `check`: how many things are left to
        look at (the state then reads "Finished, n to check"); `on_show` opens them. `summary` replaces the line.
        The measured step times go to the store (the next run's estimate)."""
        if not self.active():
            return
        self.check, self.on_show = max(0, int(check)), on_show
        now = self.clock()
        self._close_step(now)
        if self.store is not None and self.step_keys:
            for i, secs in self.step_seconds.items():
                if 0 <= i < len(self.step_keys):
                    self.store.put(self.step_keys[i], secs)
            self.store.save()
        if self.steps and self.step is not None:
            self.step = self.steps                 # every step is done
        facts = [f for f in (facts or []) if f]
        line = fmt_duration(now - self.t0) + "."
        if facts:
            line += " " + facts[0] + "."
        if len(facts) > 1:
            line += " " + ", ".join(facts[1:]) + "."
        self._end(self.FINISHED, summary if summary is not None else line)

    def cancelled(self, note: str = "") -> None:
        self._end(self.CANCELLED, "Stopped after {}.{}".format(
            fmt_duration(self.clock() - self.t0), " " + note if note else ""))

    def fail(self, note: str = "") -> None:
        self._end(self.FAILED, "Failed after {}.{}".format(
            fmt_duration(self.clock() - self.t0), " " + note if note else ""))

    # ---- output
    def elapsed(self) -> float:
        return (self.t_end if self.t_end is not None else self.clock()) - self.t0

    def steps_done(self) -> int:
        """Steps finished: the current step is in work, the ones before it are done."""
        return 0 if self.step is None else min(int(self.step), self.steps) if self.steps else int(self.step)

    def counted(self) -> bool:
        return self.done is not None and self.total is not None and self.total > 0

    def estimate(self) -> Optional[Tuple[float, str]]:
        """(seconds left, what they rest on), or None when no measured data supports an estimate. First choice: the
        stored durations of the current step and of every step after it (their last complete run). Second: the
        rate of the current counted stage, which gives the time left in that stage only."""
        if self.state != self.RUNNING:
            return None
        now = self.clock()
        if self.store is not None and self.step_keys and self.step is not None and self.step < len(self.step_keys):
            rest = [self.store.get(k) for k in self.step_keys[self.step:]]
            if all(v is not None for v in rest):
                left = rest[0] - (now - self._step_t0)
                if left <= 0 and len(rest) == 1:
                    return 0.0, "this step is taking longer than its last run ({})".format(fmt_duration(rest[0]))
                return max(0.0, left) + sum(rest[1:]), "left, from the last run of these steps"
        if self.counted() and self._count0 is not None and self.done < self.total:
            t1, d1 = self._count0
            if now - t1 >= RATE_MIN_S and self.done - d1 >= RATE_MIN_COUNT:
                rate = (self.done - d1) / (now - t1)
                whole = self.steps <= 1
                return (self.total - self.done) / rate, "left{}, from the rate of this run".format(
                    "" if whole else " in this stage")
        return None

    # ---- text (the panel shows these; tests read them)
    def step_text(self) -> str:
        if self.step is None or not self.steps:
            return self.title
        if self.step >= self.steps:
            return "All {} steps done".format(self.steps)
        return "Step {} of {}{}".format(self.step + 1, self.steps, ": " + self.title if self.title else "")

    def stage_text(self) -> str:
        if not self.stage:
            return self.text or ("Working on this step" if self.steps else "Working")
        s = stage_label(self.stage)
        if self.counted():
            s += ": {} of {} {}".format(fmt_count(self.done), fmt_count(self.total), UNITS.get(self.stage, "done"))
        elif self.done is not None:
            s += ": {} {}".format(fmt_count(self.done), UNITS.get(self.stage, "done"))
        more = []
        tiers = self.extra.get("tiers")
        if isinstance(tiers, dict) and tiers:
            n = sum(int(v) for v in tiers.values())
            words = ", ".join("{} {}".format(int(v), TIER_WORDS.get(int(k), "way {}".format(k)))
                              for k, v in sorted(tiers.items(), key=lambda kv: int(kv[0])))
            more.append("{} planned again ({})".format(fmt_count(n), words))
        if self.extra.get("refused"):
            more.append("{} refused".format(fmt_count(int(self.extra["refused"]))))
        return s + ("; " + ", ".join(more) if more else "")

    def time_text(self) -> str:
        return "Elapsed {}".format(fmt_duration(self.elapsed()))

    def estimate_text(self) -> str:
        if self.state == self.CANCELLING:
            return "Stopping at the next safe point"
        e = self.estimate()
        if e is None:
            return "No estimate yet" if self.state == self.RUNNING else ""
        secs, basis = e
        if basis.startswith("this step"):
            return basis[0].upper() + basis[1:]
        return "About {} {}".format(fmt_duration(secs), basis)


# ---------------------------------------------------------------- widget
class ProgressPanel(QFrame):
    """The panel. It is hidden while nothing runs and no summary waits. Several operations may run at once (a model
    evaluation beside a Generate): the panel shows the one started last and falls back to the others."""

    cancel_requested = Signal(str)        # the token of the operation whose Cancel was pressed
    dismissed = Signal()

    def __init__(self, parent: Optional[QWidget] = None, store: Optional[DurationStore] = None,
                 clock=time.monotonic):
        super().__init__(parent)
        self.setObjectName("progress_panel")
        self.setFrameShape(QFrame.StyledPanel)
        self.setAccessibleName("Progress")
        self.store = store if store is not None else default_store()
        self.clock = clock
        self.quiet = False                # batch modes (frame recording): the panel never shows
        self.models: Dict[str, ProgressModel] = {}
        self._order: List[str] = []       # tokens, oldest first
        self._seq = 0
        self._shown: Optional[Tuple[str, int, int]] = None    # (token, model version, whole seconds) last painted
        self.refreshes = 0                # repaints done (tests: the throttle)

        sel = Qt.TextSelectableByMouse | Qt.TextSelectableByKeyboard
        v = QVBoxLayout(self)
        v.setContentsMargins(8, 4, 8, 4)
        v.setSpacing(3)
        top = QHBoxLayout()
        top.setSpacing(14)
        self.lbl_op = QLabel("")                       # native widgets, the system font: bold is the only accent
        f = self.lbl_op.font()
        f.setBold(True)
        self.lbl_op.setFont(f)
        self.lbl_op.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.lbl_state = QLabel("")                    # a mark and a word: nothing relies on colour
        self.lbl_state.setAccessibleName("State of the operation")
        self.lbl_state.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.lbl_time = QLabel("")
        self.lbl_time.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.lbl_eta = QLabel("")
        self.lbl_eta.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.setAccessibleName("Cancel the running operation")
        self.btn_cancel.clicked.connect(self._cancel_clicked)
        self.btn_show = QPushButton("Show problems")   # after a finish that left something to look at
        self.btn_show.setAccessibleName("Show the problems of the finished operation")
        self.btn_show.setFlat(True)
        self.btn_show.clicked.connect(self._show_clicked)
        self.btn_dismiss = QPushButton("Dismiss")
        self.btn_dismiss.setAccessibleName("Dismiss the summary")
        self.btn_dismiss.setToolTip("Hide this summary")
        self.btn_dismiss.clicked.connect(self.dismiss)
        # long texts never widen the window: these labels take the room there is, the tooltip has the whole text
        for lab in (self.lbl_op,):
            lab.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        # the title is cut to ITS width whenever that changes (the words beside it change, the display scale
        # rounds): cut once to a stale width it stayed "Generat..." at 125 percent
        self.lbl_op.installEventFilter(self)
        # a low window (compact) shows a running operation on this one line: its step and stage words after the
        # name (whole words, the tooltip has all), this bar for the stage (UI journeys F2: the two rows held the
        # window at 768 px during a Simulate at 1366 x 768)
        self.bar_line = QProgressBar()
        self.bar_line.setMaximumHeight(12)
        self.bar_line.setMinimumWidth(24)           # never widens the window: it takes the room there is, to 90 px
        self.bar_line.setMaximumWidth(90)
        self.bar_line.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.bar_line.setTextVisible(False)
        self.bar_line.setAccessibleName("Progress of the current stage")
        self.bar_line.setVisible(False)
        top.addWidget(self.lbl_op, 1)
        top.addWidget(self.lbl_state)
        top.addWidget(self.lbl_time)
        top.addWidget(self.lbl_eta)
        top.addWidget(self.bar_line)
        top.addWidget(self.btn_cancel)
        top.addWidget(self.btn_show)
        top.addWidget(self.btn_dismiss)
        v.addLayout(top)

        self.row_steps = QWidget()
        r = QHBoxLayout(self.row_steps)
        r.setContentsMargins(0, 0, 0, 0)
        self.lbl_step = QLabel("")
        self.lbl_step.setTextInteractionFlags(sel)
        self.bar_steps = QProgressBar()                # the look of the Model tab's bar (studio.model_ui)
        self.bar_steps.setMaximumHeight(12)
        self.bar_steps.setTextVisible(False)
        self.bar_steps.setAccessibleName("Steps done")
        self.lbl_step.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        r.addWidget(self.lbl_step, 3)
        r.addWidget(self.bar_steps, 2)
        v.addWidget(self.row_steps)

        self.row_stage = QWidget()
        r = QHBoxLayout(self.row_stage)
        r.setContentsMargins(0, 0, 0, 0)
        self.lbl_stage = QLabel("")
        self.lbl_stage.setTextInteractionFlags(sel)
        self.bar_stage = QProgressBar()
        self.bar_stage.setMaximumHeight(12)
        self.bar_stage.setTextVisible(False)
        self.bar_stage.setAccessibleName("Progress of the current stage")
        self.lbl_stage.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        r.addWidget(self.lbl_stage, 3)
        r.addWidget(self.bar_stage, 2)
        v.addWidget(self.row_stage)

        self.lbl_summary = QLabel("")
        self.lbl_summary.setWordWrap(True)
        self.lbl_summary.setTextInteractionFlags(sel)
        self.lbl_summary.setAccessibleName("Summary of the last operation")
        v.addWidget(self.lbl_summary)

        self.timer = QTimer(self)
        self.timer.setInterval(REFRESH_MS)
        self.timer.timeout.connect(self.refresh)
        self.setVisible(False)

    # ---- operations
    def begin(self, operation: str, steps: int = 0, step_keys: Optional[List[str]] = None,
              on_cancel: Optional[Callable] = None, keep_summary: bool = True) -> ProgressModel:
        """A new operation; the panel shows it. `on_cancel`: what Cancel calls (None: the button is disabled).
        `keep_summary`: False for small background work whose end needs no summary line."""
        self._seq += 1
        token = "op{}".format(self._seq)
        m = ProgressModel(operation, steps, step_keys, self.store, self.clock, on_cancel, token, keep_summary)
        # summaries of ended operations give way to the new one
        for t in [t for t in self._order if not self.models[t].active()]:
            self._drop(t)
        self.models[token] = m
        self._order.append(token)
        if not self.timer.isActive():
            self.timer.start()
        self.refresh(force=True)
        return m

    def _drop(self, token: str) -> None:
        self.models.pop(token, None)
        if token in self._order:
            self._order.remove(token)

    def on_event(self, ev) -> None:
        """The slot of every worker's event signal: the event goes to the operation its token names. An event of an
        operation that ended or was dismissed is dropped."""
        ev = as_event(ev)
        m = self.models.get(ev.operation)
        if m is not None:
            m.handle(ev)

    def end(self, m: Optional[ProgressModel], how: str = "finish", facts=None, note: str = "", check: int = 0,
            on_show: Optional[Callable] = None, summary: Optional[str] = None) -> None:
        """Finish, cancel or fail an operation of this panel (how: "finish", "cancel", "fail"). For a finish:
        `check` things are left to look at and `on_show` opens them ("Show problems"); `summary` replaces the
        summary line (the Ready line of start-up)."""
        if m is None or m.token not in self.models:
            return
        if how == "finish":
            m.finish(facts, check, on_show, summary)
        elif how == "cancel":
            m.cancelled(note)
        else:
            m.check, m.on_show = check, on_show       # a failure that lists what is missing: "Show problems"
            m.fail(note)
        self._ended = getattr(self, "_ended", 0) + 1
        m.ended_order = self._ended                    # the summary shown is of the operation that ended last
        if not m.keep_summary:
            self._drop(m.token)
        self.refresh(force=True)

    def current(self) -> Optional[ProgressModel]:
        """The operation shown: the running one started last, else the summary of the one that ended last."""
        for t in reversed(self._order):
            if self.models[t].active():
                return self.models[t]
        if not self._order:
            return None
        return max((self.models[t] for t in self._order), key=lambda x: getattr(x, "ended_order", 0))

    def dismiss(self) -> None:
        """Hide the summary (ended operations are forgotten; running ones stay)."""
        for t in [t for t in self._order if not self.models[t].active()]:
            self._drop(t)
        self.refresh(force=True)
        self.dismissed.emit()

    def _show_clicked(self) -> None:
        m = self.current()
        if m is not None and m.on_show is not None:
            try:
                m.on_show()
            except Exception:   # noqa: BLE001 - the panel never raises into the event loop
                pass

    def _cancel_clicked(self) -> None:
        m = self.current()
        if m is not None and m.request_cancel():
            self.cancel_requested.emit(m.token)
            self.refresh(force=True)

    # ---- painting
    def refresh(self, force: bool = False) -> None:
        """Bring the widgets up to the shown operation. Called by the timer; does nothing when nothing changed."""
        m = self.current()
        if m is None:
            self.timer.stop()
            self._shown = None
            self.setVisible(False)
            return
        key = (m.token, m.version, int(m.elapsed()))
        if key == self._shown and not force:
            return
        self._shown = key
        self.refreshes += 1
        running = m.active()
        if not any(x.active() for x in self.models.values()):
            self.timer.stop()
        self.lbl_op.setText(m.operation)
        self.lbl_op.setToolTip(m.operation)
        self.lbl_state.setText(m.state_text())
        self.lbl_time.setText(m.time_text())
        self.lbl_eta.setText(m.estimate_text())
        self.lbl_eta.setVisible(running)
        self.btn_cancel.setVisible(running)
        self.btn_cancel.setEnabled(m.state == m.RUNNING and m.on_cancel is not None)
        self.btn_cancel.setToolTip("Stop this operation (Esc)" if m.on_cancel is not None
                                   else "This operation cannot be stopped; it ends by itself")
        self.btn_dismiss.setVisible(not running)
        self.btn_show.setVisible(m.state in (m.FINISHED, m.FAILED) and m.check > 0 and m.on_show is not None)
        one = self.compact and running              # a low window: the running operation on one line
        self.row_steps.setVisible(running and m.steps > 0 and not one)
        self.row_stage.setVisible(running and not one)
        self.bar_line.setVisible(one)
        # an ended operation in a low window: its summary on the name's line (below). Set once: shown and hidden
        # again in one pass, the summary row's height stayed in the window's minimum (749 px at 1366 x 768)
        self.lbl_summary.setVisible(not running and not (self.compact and bool(m.summary)))
        if running:
            if m.steps > 0:
                self.lbl_step.setText(m.step_text())
                self.lbl_step.setToolTip(m.step_text())
                self.bar_steps.setRange(0, m.steps)
                self.bar_steps.setValue(m.steps_done())
                self.bar_steps.setAccessibleDescription("{} of {} steps done".format(m.steps_done(), m.steps))
            st = m.stage_text()
            self.lbl_stage.setText(st)
            self.lbl_stage.setToolTip(st)
            if m.counted():
                self.bar_stage.setRange(0, int(m.total))
                self.bar_stage.setValue(min(int(m.done), int(m.total)))
            else:
                self.bar_stage.setRange(0, 0)          # busy bar: no count is known, no percentage is invented
            self.bar_stage.setAccessibleDescription(st)
            self.bar_line.setRange(self.bar_stage.minimum(), self.bar_stage.maximum())
            self.bar_line.setValue(self.bar_stage.value())
            self.bar_line.setAccessibleDescription(st)
            if one:
                words = [m.step_text()] if m.steps > 0 else []
                self._op_full = "{}: {}".format(m.operation, "; ".join(t for t in words + [st] if t))
                self.lbl_op.setToolTip(self._op_full)
        else:
            self.lbl_summary.setText(m.summary)
            if self.compact and m.summary:
                # a low window (1366 x 768): the ended operation on one line, its summary beside the name, cut
                # with "..." where the line ends; the whole text is the tooltip
                self._op_full = "{}: {}".format(m.operation, m.summary)
                self.lbl_op.setToolTip(self._op_full)
        self._op_full = self._op_full if (self.compact and (running or m.summary)) else m.operation
        self._elide_op()
        self.updateGeometry()                       # the window's layout reads this panel's new height
        if not self.quiet:
            self.setVisible(True)

    compact = False          # set by the window: one line for an ended operation (a low window)
    _op_full = ""

    def set_compact(self, on: bool) -> None:
        if bool(on) != self.compact:
            self.compact = bool(on)
            self.refresh(force=True)

    def _elide_op(self) -> None:
        """The operation line in the room it has, in whole words (fit_words); the tooltip has all of it."""
        w = self.lbl_op.width()
        text = self._op_full or ""
        self.lbl_op.setText(fit_words(self.lbl_op.fontMetrics(), text, w))

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._elide_op()

    def eventFilter(self, obj, e):
        from PySide6.QtCore import QEvent
        if obj is getattr(self, "lbl_op", None) and e.type() == QEvent.Resize:
            self._elide_op()
        return super().eventFilter(obj, e)

    def snapshot(self) -> Dict[str, object]:
        """What the panel shows, as text (tests, the evidence manifest)."""
        m = self.current()
        if m is None:
            return {"visible": False}
        return {"visible": self.isVisibleTo(self.parentWidget()) if self.parentWidget() else self.isVisible(),
                "operation": m.operation, "state": self.lbl_state.text(), "time": self.lbl_time.text(),
                "estimate": self.lbl_eta.text() if m.active() else "",
                "step": self.lbl_step.text() if m.active() and m.steps else "",
                "stage": self.lbl_stage.text() if m.active() else "",
                "stage_bar": "busy" if self.bar_stage.maximum() == 0 else "{}/{}".format(
                    self.bar_stage.value(), self.bar_stage.maximum()),
                "summary": self.lbl_summary.text() if not m.active() else ""}


# ---------------------------------------------------------------- start-up
class StartupSplash(QWidget):
    """A small window shown from the first moment of start-up: the name, a status line, a busy bar. status(text)
    repaints at once (the event loop is not running yet)."""

    def __init__(self):
        super().__init__(None, Qt.SplashScreen | Qt.FramelessWindowHint)
        self.setObjectName("startup_splash")
        self.setAccessibleName("lithocam studio is starting")
        self.t0 = time.monotonic()
        v = QVBoxLayout(self)
        v.setContentsMargins(24, 18, 24, 18)
        title = QLabel("lithocam studio")
        title.setStyleSheet("font-size: 16pt; font-weight: bold")
        self.lbl_status = QLabel("Starting ...")
        self.lbl_status.setAccessibleName("Start-up status")
        self.lbl_status.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.bar = QProgressBar()
        self.bar.setRange(0, 0)
        self.bar.setMaximumHeight(12)
        self.bar.setTextVisible(False)
        self.bar.setAccessibleName("Start-up in progress")
        v.addWidget(title)
        v.addWidget(self.lbl_status)
        v.addWidget(self.bar)
        self.setFixedSize(440, 120)
        self.lines: List[str] = []

    def status(self, text: str) -> None:
        self.lines.append(str(text))
        self.lbl_status.setText(str(text))
        app = QApplication.instance()
        if app is not None and self.isVisible():
            app.processEvents()

    def finish(self) -> float:
        """Close the splash; returns the seconds it was up."""
        self.close()
        return time.monotonic() - self.t0


BATCH_FLAGS = ("--record", "--smoke", "--teach-smoke", "--teach-record", "--idle-exit", "--check")


def start_splash(argv=None) -> Optional[StartupSplash]:
    """Make the QApplication (if none exists) and show the splash, before the heavy imports of the studio. None in
    the batch modes (frame recording, smoke runs): nothing extra is on the screen there."""
    argv = list(sys.argv if argv is None else argv)
    if any(f in argv for f in BATCH_FLAGS):
        return None
    offscreen_guard()
    app = QApplication.instance() or QApplication(argv)
    sp = StartupSplash()
    scr = app.primaryScreen()
    if scr is not None:
        g = scr.availableGeometry()
        sp.move(g.center().x() - sp.width() // 2, g.center().y() - sp.height() // 2)
    sp.show()
    sp.status("Loading the geometry core and the interface ...")
    return sp


def attach(window) -> ProgressPanel:
    """The panel contract of studio.panels: put the progress panel under the 3D view of the main window
    (window.centre_layout, below the view) and make it window.progress_panel, which the window's long operations
    report to."""
    panel = ProgressPanel(window)
    window.centre_layout.insertWidget(1, panel)
    window.progress_panel = panel
    return panel


__all__ = ["attach", "ProgressModel", "ProgressPanel", "StartupSplash", "start_splash", "offscreen_guard", "fmt_duration",
           "fmt_count", "REFRESH_MS"]
