# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Time panel: what the last Generate result costs in time, per step and in total, before a program is posted.

Every number comes from code lithocam already has:

  time and path     lithocam.estimate.estimate on the result's post records, with the limits the API's
                    Session.estimate uses (studio.stone_api._limits): cutting time, time in air (links and joint
                    moves), waiting (dwells and timed pauses), cut and air path, counted tool changes, table turns
                    and operator stops. The lower number is the blended law, the upper one stop-and-go
                    (docs/ESTIMATE.md). Events have no duration in a result: they are counted and shown as not timed.
  per step          the same estimator on the records of each step. A result's records carry no step number, so
                    `record_slices` finds each motion record's step from the joint samples of the result's segments
                    (the records are a subsequence of the samples). A slice starts at the first record after the
                    last motion of the step before it; the estimator's state at that point (speed, tool, joints,
                    pose, table angle) is given to it as three leading records that take no time.
  feed, spindle     studio.sheet.step_rows (the values the setup sheet prints)
  stone removed     the stock run, per step, by studio.sheet.step_rows
  feed limit        the step's badge and tooltip of the work tree (studio.process.StepFeed), when the stock run is in

Nothing here is a cutting value or a time law of its own. The panel says "estimate" on every time.

Contract: `attach(window)` adds the Time tab and registers `refresh(window)`. `report(...)` is the model without Qt.
"""
from __future__ import annotations

import types
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from .. import estimate as EST, post
from . import cost_util as U
from . import theme

TITLE = "Time"


@dataclass
class StepTime:
    step: int                       # 0-based program step
    title: str
    cut_s: float = 0.0              # blended law
    air_s: float = 0.0              # links (linear moves in air) and joint moves
    wait_s: float = 0.0             # dwells and timed pauses
    seconds: float = 0.0            # cut + air + wait (blended)
    seconds_stop_go: float = 0.0
    cut_mm: float = 0.0
    air_mm: float = 0.0
    events: Dict[str, int] = field(default_factory=dict)
    removed_mm3: Optional[float] = None      # None: no stock run, or the step removed nothing the run recorded
    feed: float = 0.0               # mm/min (0: not a cutting step of the setup sheet)
    rpm: float = 0.0
    tools: List[str] = field(default_factory=list)
    basis: str = ""                 # tooltip: feeds used, limits applied


@dataclass
class TimeReport:
    total: Optional[EST.Estimate]
    steps: List[StepTime]
    limits: Optional[EST.Limits]
    removed_mm3: Optional[float]            # of the whole stock run; None without one
    basis: str = ""                         # tooltip of the total
    join_s: float = 0.0                     # total minus the sum of the steps (runs that cross a step boundary)

    @property
    def cut_s(self) -> float:
        return float(self.total.motion["cut_s"]) if self.total else 0.0

    @property
    def air_s(self) -> float:
        return float(self.total.motion["link_s"] + self.total.motion["joint_s"]) if self.total else 0.0

    @property
    def wait_s(self) -> float:
        return float(self.total.motion["dwell_s"]) if self.total else 0.0


# ---------------------------------------------------------------- records of each step
def record_steps(expansion) -> List[Optional[int]]:
    """The program step of every post record (None before the first motion that matches a sample). A motion
    record's joints are looked up among the samples of the segments, in order; a record without a match keeps the
    step of the one before it."""
    recs = expansion.records
    segs = [s for s in expansion.segments if len(s.q)]
    out: List[Optional[int]] = [None] * len(recs)
    mot = [k for k, r in enumerate(recs) if r.kind in ("movej", "movel") and r.data.get("q") is not None]
    if not segs or not mot:
        return out
    dof = segs[0].q.shape[1]
    Q = np.vstack([np.asarray(s.q, float).reshape(-1, dof) for s in segs])
    step_of = np.concatenate([np.full(len(s.q), int(s.step)) for s in segs])
    R = np.array([np.asarray(recs[k].data["q"], float).reshape(-1)[:dof] if len(recs[k].data["q"]) >= dof
                  else np.full(dof, np.nan) for k in mot])
    w = np.sqrt(np.arange(2.0, 2.0 + dof))             # one number per joint vector; equal vectors give equal numbers
    hs, hr = Q @ w, R @ w
    order = np.argsort(hs, kind="stable")
    sorted_h = hs[order]
    lo, hi = np.searchsorted(sorted_h, hr, "left"), np.searchsorted(sorted_h, hr, "right")
    ptr, cur = 0, None
    for j, k in enumerate(mot):
        cand = order[lo[j]:hi[j]]                       # sample indices with these joints, ascending
        if len(cand):
            t = int(np.searchsorted(cand, ptr))
            if t < len(cand) and np.array_equal(Q[cand[t]], R[j]):
                ptr = int(cand[t])
                cur = int(step_of[ptr])
        out[k] = cur
    return out


def record_slices(expansion) -> List[Tuple[Optional[int], int, int]]:
    """[(step, a, b)]: consecutive slices records[a:b] that cover the record stream, one per run of motions of one
    step. A slice starts at the first record after the last motion of the step before it (a dwell that follows that
    motion stays with it), so a tool change, a spindle start or a table turn before a step counts for that step."""
    recs = expansion.records
    steps = record_steps(expansion)
    mot = [k for k in range(len(recs)) if steps[k] is not None]
    if not mot:
        return [(None, 0, len(recs))]
    out = []
    a, cur, prev = 0, steps[mot[0]], mot[0]
    for k in mot[1:]:
        if steps[k] != cur:
            b = prev + 1
            while b < k and recs[b].kind == "dwell":
                b += 1
            out.append((cur, a, b))
            a, cur = b, steps[k]
        prev = k
    out.append((cur, a, len(recs)))
    return out


class _State:
    """The estimator's carried state, updated record by record (one pass over the stream for all slices)."""

    def __init__(self):
        self.lin = self.joint = self.tool = self.q = self.pose = self.e1 = None

    def feed(self, r):
        d = r.data
        if r.kind == "movel":
            self.q = d.get("q")
            if d.get("pose") is not None:
                self.pose = d.get("pose")
            if d.get("e1") is not None:
                self.e1 = d.get("e1")
        elif r.kind == "movej":
            self.q = d.get("q")
            self.pose = d.get("pose")
            if d.get("e1") is not None:
                self.e1 = d.get("e1")
        elif r.kind == "speed":
            self.lin = d.get("linear") or self.lin
            self.joint = d.get("joint") or self.joint
        elif r.kind in ("tool", "tool_change"):
            self.tool = d.get("id", self.tool)

    def records(self) -> list:
        pre = []
        sp = {k: v for k, v in (("linear", self.lin), ("joint", self.joint)) if v}
        if sp:
            pre.append(post.Rec("speed", sp))
        if self.tool is not None:
            pre.append(post.Rec("tool", {"id": self.tool}))
        if self.q is not None:
            d = {"q": self.q}
            if self.pose is not None:
                d["pose"] = self.pose
            if self.e1 is not None:
                d["e1"] = self.e1
            pre.append(post.Rec("movej", d))
        return pre


def limits_of(station) -> EST.Limits:
    """The limits Session.estimate uses for this station (the table's E1 speed when the station gives one)."""
    from . import stone_api
    return stone_api._limits(types.SimpleNamespace(station=station), None)


def _limits_text(L: EST.Limits) -> str:
    out = ["Limits used: joint speed {:g} rad/s (joint moves at {:g} of it until the program sets a speed), joint "
           "acceleration {:g} rad/s2, linear acceleration {:g} m/s2, linear speed {:g} mm/s until the program sets "
           "one.".format(L.joint_speed_max, L.movej_fraction, L.joint_accel, L.linear_accel, L.linear_speed)]
    out.append("Corners: blend {:g} mm where a move carries none ({}).".format(
        L.blend_mm, "the speed drops at corners" if L.corner_speed else "corners at full speed"))
    out.append("Table turns with the arm (E1): {}.".format(
        "{:g} deg/s".format(L.e1_speed_deg_s) if L.e1_speed_deg_s else "not timed, the station gives no E1 speed"))
    return "\n".join(out)


def report(station, expansion, prog=None, tools: Optional[dict] = None, run=None, step_feeds: Optional[dict] = None
           ) -> TimeReport:
    """The time report of an expansion. run: its stock run (studio.process.StockRun) or None. step_feeds:
    {id(step) or step index: studio.process.StepFeed} or None."""
    from . import sheet
    if expansion is None or not expansion.records:
        return TimeReport(None, [], None, None)
    L = limits_of(station)
    recs = expansion.records
    total = EST.estimate(recs, getattr(prog, "name", ""), L)
    sheet_rows = {}
    try:
        sheet_rows = {r["step"] - 1: r for r in sheet.step_rows(station, expansion, prog, tools, run)}
    except Exception:   # noqa: BLE001 - the feeds and volumes are extra columns; the times stand without them
        sheet_rows = {}
    rate = [m.strip() for m in expansion.messages if m.strip().startswith("rate check")]
    rows: Dict[int, StepTime] = {}
    order: List[int] = []
    state = _State()
    at = 0
    for step, a, b in record_slices(expansion):
        for r in recs[at:a]:
            state.feed(r)
        at = a
        e = EST.estimate(state.records() + list(recs[a:b]), "", L)
        key = -1 if step is None else int(step)
        if key not in rows:
            rows[key] = StepTime(key, U.step_title(prog, None if key < 0 else key))
            order.append(key)
        st = rows[key]
        st.cut_s += e.motion["cut_s"]
        st.air_s += e.motion["link_s"] + e.motion["joint_s"]
        st.wait_s += e.motion["dwell_s"]
        st.seconds += sum(e.motion.values())
        st.seconds_stop_go += e.seconds_stop_go
        st.cut_mm += e.lengths["cut_mm"]
        st.air_mm += e.lengths["link_mm"]
        for k, v in e.events.items():
            st.events[k] = st.events.get(k, 0) + int(v)
    feeds = step_feeds or {}
    for key in order:
        st = rows[key]
        sr = sheet_rows.get(key)
        lines = ["Estimate. Blended law {} (lower), stop-and-go {} (upper).".format(
            U.fmt_time(st.seconds), U.fmt_time(st.seconds_stop_go))]
        if sr is not None:
            st.feed, st.rpm, st.tools = float(sr["feed"] or 0), float(sr["rpm"] or 0), list(sr["tools"])
            st.removed_mm3 = sr["removed"]
            lines.append("Feed used: {} mm/min; spindle {} rev/min; tool {}.".format(
                "{:.0f}".format(st.feed) if st.feed else "not set", "{:.0f}".format(st.rpm) if st.rpm else "not set",
                ", ".join(st.tools) or "none"))
        else:
            lines.append("No cutting move in this step: moves in air only.")
        lines.append("Moves in air run at the station's rapid speed near the stone ({:g} mm/s) or at the speed the "
                     "link planner posted.".format(float(station.rapid_speed)))
        sf = None
        if prog is not None and 0 <= key < len(prog.steps):
            sf = feeds.get(id(prog.steps[key]), feeds.get(key))
        if sf is not None:
            lines.append("Feed limit: " + sf.badge())
            lines.append(sf.limit.text())
        ev = [(n, k.replace("_", " ")) for k, n in st.events.items() if n and k != "process_switch"]
        if ev:
            lines.append("Not timed (a result holds no duration for them): " +
                         ", ".join("{} x {}".format(n, k) for n, k in ev) + ".")
        st.basis = "\n".join(lines)
    steps = [rows[k] for k in order]
    basis = ["Estimate from the program records (lithocam.estimate): {} with blended corners (lower), {} with a stop "
             "at every point (upper).".format(U.fmt_time(total.seconds), U.fmt_time(total.seconds_stop_go)),
             _limits_text(L)]
    basis += ["Applied at Generate: " + m for m in rate]
    if total.untimed:
        basis.append("Counted, not timed: " + "; ".join(total.untimed) + ".")
    basis.append("No jerk limit and no controller look-ahead are modelled. Calibrate with a measured job before "
                 "trusting absolute times.")
    join = float(total.seconds) - sum(s.seconds for s in steps)
    return TimeReport(total, steps, L, float(run.total_removed) if run is not None else None, "\n".join(basis), join)


# ---------------------------------------------------------------- Qt
# the series of a bar: (StepTime attribute, word in the legend, how it is drawn in the step's category colour)
SERIES = (("cut_s", "Cutting", "solid"), ("air_s", "Moving in air", "light"), ("wait_s", "Waiting", "hatched"))
BAR_GAP = 2.0
NAME_MAX_PX = 240               # a step's name beside its bar is shortened with "..." beyond this width
NO_CATEGORY = "cat_setup"        # a row that is not one program step (the Setup colour, studio.theme)


def bar_segments(values, top: float, width: float) -> List[Tuple[float, float]]:
    """(x, w) of each series of one stacked bar `width` wide, for `values` (seconds) against the longest step
    `top`: widths in the ratio of the values, a gap between two drawn segments."""
    out, x = [], 0.0
    for v in values:
        w = max(0.0, float(width) * float(v) / top) if top > 0 else 0.0
        out.append((x, w))
        if w >= 0.5:
            x += w + BAR_GAP
    return out


def step_colour(prog, step: int) -> str:
    """The category colour of a program step (catalog.CATEGORY_COLOUR), as on its badge everywhere else."""
    from . import catalog
    if prog is not None and 0 <= step < len(prog.steps):
        return theme.category(prog.steps[step].spec.category)
    return theme.c(NO_CATEGORY)


def _make_classes():
    from PySide6 import QtCore, QtGui, QtWidgets
    from . import cost_look as LK
    Qt = QtCore.Qt

    def brush(colour: str, how: str):
        c = QtGui.QColor(colour)
        if how == "light":
            return QtGui.QBrush(c.lighter(165))
        if how == "hatched":
            return QtGui.QBrush(c, Qt.BDiagPattern)
        return QtGui.QBrush(c)

    class Swatch(QtWidgets.QWidget):
        """A legend square: how a series is drawn (solid, light, hatched), in a neutral colour."""

        def __init__(self, how: str):
            super().__init__()
            self.how = how
            self.setFixedSize(14, 12)

        def paintEvent(self, _e):
            p = QtGui.QPainter(self)
            p.setPen(QtGui.QPen(self.palette().color(QtGui.QPalette.Mid), 1))
            p.setBrush(brush(theme.c(NO_CATEGORY), self.how))
            p.drawRect(0, 0, self.width() - 1, self.height() - 1)
            p.end()

    class Bar(QtWidgets.QWidget):
        """One stacked bar in the step's category colour. The legend above the bars names the series; the
        accessible name says the times."""

        def __init__(self, row: StepTime, top: float, colour: str):
            super().__init__()
            self.row, self.top, self.colour = row, top, colour
            self.setFixedHeight(14)
            self.setMinimumWidth(60)
            self.setAccessibleName(", ".join("{} {}".format(word.lower(), U.fmt_time(getattr(row, attr)))
                                             for attr, word, _h in SERIES))

        def values(self):
            return [float(getattr(self.row, attr)) for attr, _w, _h in SERIES]

        def paintEvent(self, _e):
            p = QtGui.QPainter(self)
            usable = self.width() - BAR_GAP * (len(SERIES) - 1)
            for (x, w), (_a, _word, how) in zip(bar_segments(self.values(), self.top, usable), SERIES):
                if w >= 0.5:
                    p.setPen(QtGui.QPen(QtGui.QColor(self.colour), 1) if how != "solid" else Qt.NoPen)
                    p.setBrush(brush(self.colour, how))
                    p.drawRect(QtCore.QRectF(x, 0, w - (1 if how != "solid" else 0), self.height() - 1))
            p.end()

    class StepBars(QtWidgets.QWidget):
        """A legend, then one row per step: the step with its badge as a link, its stacked bar, its time. A click
        on the link, or Enter on it, emits `picked(step)`."""
        picked = QtCore.Signal(int)

        def __init__(self):
            super().__init__()
            self.rows: List[StepTime] = []
            self.current = None
            self.buttons: Dict[int, object] = {}
            self.bars: List[Bar] = []
            self.col = QtWidgets.QVBoxLayout(self)
            self.col.setContentsMargins(0, 0, 4, 0)
            self.col.setSpacing(6)

        def set_rows(self, rows: List[StepTime], prog=None):
            self.rows = list(rows)
            LK.clear(self.col)
            self.buttons, self.bars = {}, []
            if not rows:
                self.col.addStretch(1)
                return
            legend = QtWidgets.QHBoxLayout()
            legend.setSpacing(14)
            for _attr, word, how in SERIES:
                one = QtWidgets.QHBoxLayout()
                one.setSpacing(5)
                one.addWidget(Swatch(how))
                one.addWidget(LK.label(word))
                legend.addLayout(one)
            legend.addWidget(LK.label("Each bar has the colour of its step."))
            legend.addStretch(1)
            holder = QtWidgets.QWidget()
            holder.setLayout(legend)
            self.col.addWidget(holder)
            grid = QtWidgets.QGridLayout()
            grid.setHorizontalSpacing(10)
            grid.setVerticalSpacing(4)
            grid.setColumnStretch(1, 1)
            top = max([r.seconds for r in rows] + [1e-9])
            for k, r in enumerate(rows):
                name = r.title.split(": ", 1)[-1]
                full = "{}. {}".format(r.step + 1, name) if r.step >= 0 else name
                # a long step name is shortened with "..." so the bar and the time stay in view in a narrow panel;
                # the full name is in the tooltip and the accessible name
                b = LK.link(QtGui.QFontMetrics(LK.label("").font()).elidedText(full, Qt.ElideRight, NAME_MAX_PX))
                if prog is not None and 0 <= r.step < len(prog.steps):
                    from .app import step_icon
                    b.setIcon(step_icon(prog.steps[r.step].spec))       # the step's badge, as in the work tree
                b.setToolTip(full + "\n\n" + r.basis if r.basis else full)
                b.setAccessibleName("Step {}: {}, {}. Select it in the program.".format(
                    r.step + 1, name, U.fmt_time(r.seconds)))
                b.clicked.connect(lambda _c=False, s=r.step: self.picked.emit(s) if s >= 0 else None)
                bar = Bar(r, top, step_colour(prog, r.step))
                bar.setToolTip(r.basis)
                t = LK.label(U.fmt_time(r.seconds))
                t.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
                t.setToolTip(r.basis)
                grid.addWidget(b, k, 0, Qt.AlignLeft)
                grid.addWidget(bar, k, 1)
                grid.addWidget(t, k, 2)
                self.buttons[r.step] = b
                self.bars.append(bar)
            gh = QtWidgets.QWidget()
            gh.setLayout(grid)
            self.col.addWidget(gh)
            self.col.addStretch(1)
            cur, self.current = self.current, None
            self.set_current(cur)

        def set_current(self, step):
            if step == self.current:
                return
            self.current = step
            for s, b in self.buttons.items():
                f = b.font()
                f.setBold(s == step)
                f.setUnderline(s == step)
                b.setFont(f)

        def bar_rects(self, width: float = 600.0) -> List[List[Tuple[str, float, float]]]:
            """Per row the (series, x, width) of its bar when the bar is `width` wide."""
            top = max([r.seconds for r in self.rows] + [1e-9])
            return [[(attr, x, w) for (attr, _w, _c), (x, w) in
                     zip(SERIES, bar_segments([getattr(r, a) for a, _w2, _c2 in SERIES], top, width))]
                    for r in self.rows]

    class TimePanel(QtWidgets.QWidget):
        COLUMNS = ("Step", "Total", "Cutting", "Moving in air", "Waiting", "Path cut", "Path in air",
                   "Stone removed", "Feed", "Not timed")

        def __init__(self, window):
            super().__init__()
            self.window = window
            self.report: Optional[TimeReport] = None
            self._seen = None
            self._hint_step = None
            lay, head = LK.panel_frame(self, TITLE, "Estimate from the feeds in each step")
            self._head = head
            self._head_narrow = None
            self._head_gap = QtWidgets.QSpacerItem(0, 0, QtWidgets.QSizePolicy.Expanding,
                                                   QtWidgets.QSizePolicy.Minimum)
            self._head2_gap = QtWidgets.QSpacerItem(0, 0, QtWidgets.QSizePolicy.Expanding,
                                                    QtWidgets.QSizePolicy.Minimum)
            self.help = head.itemAt(1).widget()      # hidden on a narrow panel (fit): the header then fits
            self.program = LK.label("")              # which program the estimate is for
            head.insertWidget(1, self.program)
            self.total = LK.label("No estimate yet", "headline")
            head.addWidget(self.total)
            self.total_word = LK.label("")
            head.addWidget(self.total_word)
            self._head2_row = QtWidgets.QWidget()
            self._head2 = QtWidgets.QHBoxLayout(self._head2_row)
            self._head2.setContentsMargins(0, 0, 0, 0)
            self._head2.setSpacing(10)
            self._head2_row.hide()
            lay.addWidget(self._head2_row)
            self.bars = StepBars()
            self.bars.picked.connect(self.pick)
            sa = QtWidgets.QScrollArea()
            sa.setWidget(self.bars)
            sa.setWidgetResizable(True)
            sa.setFrameShape(QtWidgets.QFrame.NoFrame)
            self.table = QtWidgets.QTableWidget(0, len(self.COLUMNS))
            self.table.setHorizontalHeaderLabels(list(self.COLUMNS))
            self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
            self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
            self.table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
            self.table.verticalHeader().setVisible(False)
            self.table.setAccessibleName("Time, path and stone removed for each step")
            self.table.cellClicked.connect(lambda r, _c: self.pick(self.table.item(r, 0).data(Qt.UserRole)))
            self.table.cellActivated.connect(lambda r, _c: self.pick(self.table.item(r, 0).data(Qt.UserRole)))
            split = QtWidgets.QSplitter(Qt.Horizontal)
            split.addWidget(sa)
            split.addWidget(self.table)
            split.setStretchFactor(0, 4)
            split.setStretchFactor(1, 5)
            for part in (sa, self.table):                # both scroll: they never hold the Output dock taller
                part.setMinimumHeight(LK.SCROLL_MIN_HEIGHT)
            lay.addWidget(split, 1)
            self._split = split
            # a narrow panel (a 1366 x 768 screen) shows the bars or the numbers, not both side by side
            self._bars_area, self._numbers_wanted = sa, False
            self.toggle = LK.link("Show the numbers")
            self.toggle.clicked.connect(self._toggle_numbers)
            head.addWidget(self.toggle)
            foot = QtWidgets.QHBoxLayout()
            self.hint = LK.label("")
            self.hint_link = LK.link("Show the step")
            self.hint_link.clicked.connect(lambda: self.pick(self._hint_step, frame=True))
            foot.addWidget(self.hint)
            foot.addWidget(self.hint_link)
            foot.addStretch(1)
            lay.addLayout(foot)
            self.detail = LK.label("Press Generate (F5) to get a result.", wrap=True)
            lay.addWidget(self.detail)
            self.hint.hide()
            self.hint_link.hide()
            tree = getattr(window, "tree", None)
            if tree is not None:
                tree.itemSelectionChanged.connect(self.follow_selection)

        NARROW = 900            # px: below this width the bars and the table take turns

        def _toggle_numbers(self):
            self._numbers_wanted = not self._numbers_wanted
            self.fit()

        def fit(self, width: Optional[int] = None):
            """Bars and table side by side when the panel is wide; one of them, with a link to the other, when it
            is narrow. In narrow mode the total moves onto a second header row so the header never widens a narrow
            window (e.g. 1366 x 768 with wider runner fonts)."""
            narrow = (self.width() if width is None else width) < self.NARROW
            if narrow != self._head_narrow:
                self._head_narrow = narrow
                for box in (self._head, self._head2):
                    for w_ in (self.total, self.total_word, self.toggle):
                        box.removeWidget(w_)
                    box.removeItem(self._head_gap)
                    box.removeItem(self._head2_gap)
                if narrow:
                    self._head.addItem(self._head_gap)
                    self._head.addWidget(self.toggle)
                    self._head2.addWidget(self.total)
                    self._head2.addWidget(self.total_word)
                    self._head2.addItem(self._head2_gap)
                    self._head2_row.show()
                else:
                    self._head2_row.hide()
                    self._head.addWidget(self.total)
                    self._head.addWidget(self.total_word)
                    self._head.addWidget(self.toggle)
                self.total.setVisible(True)
                self.total_word.setVisible(True)
            self.toggle.setVisible(narrow)
            self.help.setVisible(not narrow)         # the header fits a narrow Output area in the system font
            self.toggle.setText("Show the bars" if self._numbers_wanted else "Show the numbers")
            self._bars_area.setVisible(not narrow or not self._numbers_wanted)
            self.table.setVisible(not narrow or self._numbers_wanted)
            if not narrow and getattr(self, "_was_narrow", None) is not False:
                # the panel became wide: the bars take close to half of it. Later resizes keep the user's split
                full = max(self.width() if width is None else width, 2)
                self._split.setSizes([int(full * 0.45), int(full * 0.55)])
            self._was_narrow = narrow
            return narrow

        def resizeEvent(self, e):
            super().resizeEvent(e)
            self.fit()

        # -------------------------------------------------------- data
        def refresh(self, force: bool = False):
            w = self.window
            ex = getattr(w, "expansion", None)
            run = getattr(w, "stock_run", None)
            feeds = getattr(w, "step_feeds", None) or {}
            seen = (id(ex), id(run), len(feeds))
            if seen == self._seen and not force:
                return
            self._seen = seen
            self.show_report(report(w.station, ex, U.program_of(w), U.tools_of(w), run, feeds))

        def show_report(self, rep: TimeReport):
            self.report = rep
            t = rep.total
            prog = U.program_of(self.window)
            self.program.setText("Program '{}'.".format(prog.name) if prog is not None and t is not None else "")
            self.hint.hide()
            self.hint_link.hide()
            self._hint_step = None
            if t is None:
                self.total.setText("No estimate yet")
                self.total_word.setText("")
                self.detail.setText("Press Generate (F5) to get a result.")
                self.total.setToolTip("")
                self.bars.set_rows([])
                self.table.setRowCount(0)
                return
            if abs(t.seconds_stop_go - t.seconds) < 0.5:
                self.total.setText(U.fmt_time(t.seconds))
            else:
                self.total.setText("{} to {}".format(U.fmt_time(t.seconds), U.fmt_time(t.seconds_stop_go)))
            self.total_word.setText("total, estimate")
            self.total.setToolTip(rep.basis)
            self.total.setAccessibleName("Estimated total time " + self.total.text())
            ev = t.events
            bits = ["Cutting {}".format(U.fmt_time(rep.cut_s)), "moving in air {}".format(U.fmt_time(rep.air_s)),
                    "waiting {}".format(U.fmt_time(rep.wait_s)), "path cut {}".format(U.fmt_len(t.lengths["cut_mm"])),
                    "path in air {}".format(U.fmt_len(t.lengths["link_mm"])),
                    "stone removed {}".format(U.fmt_vol(rep.removed_mm3) if rep.removed_mm3 is not None
                                              else "not known (tick Stock)")]
            counted = [(ev.get("tool_change", 0), "tool change"), (ev.get("index", 0), "table turn"),
                       (ev.get("stop", 0), "operator stop")]
            counted = ["{} {}{}".format(n, k, "" if n == 1 else "s") for n, k in counted if n]
            line = "Estimate. " + ", ".join(bits) + "."
            if counted:
                line += " Not timed: " + ", ".join(counted) + " (the result holds no duration for them)."
            line += " The shorter time is with smooth corners, the longer with a stop at every point."
            self.detail.setText(line)
            self.detail.setToolTip(rep.basis)
            self.bars.set_rows(rep.steps, U.program_of(self.window))
            airy = [s for s in rep.steps if s.step >= 0 and s.cut_s > 0 and s.air_s > s.seconds / 3.0]
            if airy:
                worst = max(airy, key=lambda s: s.air_s)
                self._hint_step = worst.step
                self.hint.setText("Step {} spends more than a third of its time moving in air.".format(
                    worst.step + 1))
                self.hint.show()
                self.hint_link.show()
            self.table.setRowCount(len(rep.steps))
            for r, st in enumerate(rep.steps):
                nt = [(st.events.get("tool_change", 0), "tool change"), (st.events.get("index", 0), "table turn"),
                      (st.events.get("stop", 0), "operator stop")]
                cells = [st.title, U.fmt_time(st.seconds) if abs(st.seconds_stop_go - st.seconds) < 0.5 else
                         "{} to {}".format(U.fmt_time(st.seconds), U.fmt_time(st.seconds_stop_go)),
                         U.fmt_time(st.cut_s), U.fmt_time(st.air_s), U.fmt_time(st.wait_s), U.fmt_len(st.cut_mm),
                         U.fmt_len(st.air_mm),
                         "no stock run" if rep.removed_mm3 is None else U.fmt_vol(st.removed_mm3 or 0.0),
                         "{} mm/min".format(U.fmt_int(st.feed)) if st.feed else "-",
                         ", ".join("{} {}{}".format(n, k, "" if n == 1 else "s") for n, k in nt if n) or "-"]
                for c, text in enumerate(cells):
                    it = QtWidgets.QTableWidgetItem(text)
                    it.setToolTip(st.basis)
                    it.setData(Qt.UserRole, st.step)
                    if c:
                        it.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                    self.table.setItem(r, c, it)
            self.table.resizeColumnsToContents()
            self.follow_selection()

        # -------------------------------------------------------- selection
        def pick(self, step, frame: bool = False):
            """A click on a step: select it in the program (the work tree and Properties). frame: also frame the
            3D view on the step's path."""
            if step is None or int(step) < 0:
                return
            if frame:
                U.jump(self.window, step=int(step))
            else:
                U.select_step(self.window, int(step))
            self.bars.set_current(int(step))

        def follow_selection(self):
            """Show which row is the step selected in the work tree."""
            w = self.window
            prog = U.program_of(w)
            cur = None
            try:
                s = w._current_step()
            except Exception:   # noqa: BLE001
                s = None
            if s is not None and prog is not None and s in prog.steps:
                cur = prog.steps.index(s)
            self.bars.set_current(cur)
            for r in range(self.table.rowCount()):
                it = self.table.item(r, 0)
                if it is not None and it.data(Qt.UserRole) == cur:
                    self.table.blockSignals(True)
                    self.table.selectRow(r)
                    self.table.blockSignals(False)
                    return
            self.table.clearSelection()

    return StepBars, TimePanel


_CLASSES = None


def classes():
    """(StepBars, TimePanel): made on first use so that importing this module needs no Qt."""
    global _CLASSES
    if _CLASSES is None:
        _CLASSES = _make_classes()
    return _CLASSES


def panel(window):
    """The window's time panel (None before attach)."""
    return getattr(window, "time_panel", None)


def attach(window):
    """Add the Time tab to the Output tabs of the main window and keep it up to date. Returns the panel."""
    if panel(window) is not None:
        return window.time_panel
    from . import cost_look as LK
    _bars, TimePanel = classes()
    p = TimePanel(window)
    window.time_panel = p
    p.placed = LK.add_panel(window, TITLE, p)
    U.watch(window, lambda: refresh(window))
    refresh(window)
    return p


def refresh(window, force: bool = False):
    """Read the window's last result again. Cheap when nothing changed; `force` computes anyway."""
    p = panel(window)
    if p is not None:
        p.refresh(force)
