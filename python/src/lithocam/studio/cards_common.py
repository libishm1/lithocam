# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Shared pieces of the card panels (studio/tool_grid_ui.py, studio/op_cards_ui.py): the card frame, the state
marks, the colours of the drawings, a flow layout, a scale bar length and the watcher that tells a panel when the
station changed.

The cards keep the studio's look: Fusion widgets, the system font, the palette's roles (base, text, mid,
highlight, disabled text), so a dark system theme still works, and the studio's own lettered badges
(studio.app.glyph_icon) in the category colours of studio.catalog. No style sheet and no typeface of their own.
"""
from __future__ import annotations

from typing import Callable, Dict, List, Tuple

from PySide6.QtCore import QPoint, QPointF, QRect, QRectF, QSize, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPalette, QPen, QPixmap
from PySide6.QtWidgets import QLabel, QLayout, QSizePolicy

MIME = "application/x-lithocam-step"      # the palette's drag format (studio.app.MIME; a test keeps them equal)
TOOL_MIME = "application/x-lithocam-tool"  # a tool card dragged onto a step: the tool id

from . import theme  # noqa: E402

# State colours as text in the light look (studio.theme: 4.5 to 1 on their ground in both looks). Blocked is the
# normal text colour beside a cross. Drawing code asks theme.c() for the look shown now.
READY = theme.c("state_ready", "light")
CHECK = theme.c("state_check", "light")
ERROR = theme.c("state_error", "light")
TOOL_BADGE = theme.c("badge_tools", "light")   # the colour of the Tools badge in the work tree
RADIUS = 4
MARK = 12                # side of a state mark, px
BADGE = 24               # side of a card's badge, px

# Parts of a drawing, mapped to palette roles by role_colour()
SHEET, INK, FAINT, CUT, STEEL, HOLDER, STONE = "sheet", "ink", "faint", "cut", "shank", "holder", "stone"


def role_colour(pal: QPalette, key: str) -> QColor:
    """The colour of a part of a drawing from the palette: the sheet is the window colour, the cutter the base
    colour with a text-coloured outline, the shank and the stone the light mid tone, the holder the mid tone."""
    if key == SHEET:
        return pal.color(QPalette.Window)
    if key == INK:
        return pal.color(QPalette.Text)
    if key == CUT:
        return pal.color(QPalette.Base)
    if key in (STEEL, STONE):
        return pal.color(QPalette.Midlight)
    if key == HOLDER:
        return pal.color(QPalette.Mid)
    c = QColor(pal.color(QPalette.Text))      # faint: construction lines, other outlines
    c.setAlpha(150)
    return c


def small_font(base: QFont) -> QFont:
    """The widget font one point smaller (labels and hints)."""
    f = QFont(base)
    if f.pointSizeF() > 0:
        f.setPointSizeF(max(f.pointSizeF() - 1.0, 7.0))
    return f


def bold_font(base: QFont) -> QFont:
    f = QFont(base)
    f.setBold(True)
    return f


_BADGES: Dict[Tuple[str, str, int, str], QPixmap] = {}


def badge(text: str, colour: str, size: int = BADGE, status: str = "done") -> QPixmap:
    """The studio's lettered badge (studio.app.glyph_icon): a rounded square in a colour with white letters, and a
    corner dot for a partial or planned status."""
    key = (text, colour, size, status)
    if key not in _BADGES:
        from .app import glyph_icon           # at use time: the main window module is loaded by then
        _BADGES[key] = glyph_icon(text, colour, size, status).pixmap(size, size)
    return _BADGES[key]


def paint_badge(p: QPainter, x: float, y: float, text: str, colour: str, off: bool = False, status: str = "done"):
    """The badge at the top left of a card; lighter on a card that is unavailable."""
    p.save()
    if off:
        p.setOpacity(0.45)
    p.drawPixmap(QPointF(x, y), badge(text, colour, BADGE, status))
    p.restore()


def paint_frame(p: QPainter, rect: QRectF, pal: QPalette, off: bool, selected: bool = False, focused: bool = False):
    """The card: the base colour in a thin frame of the palette's mid colour; an unavailable card with a dashed
    frame; the selected card with a 2 px frame in the highlight colour; keyboard focus as a dotted ring."""
    p.setBrush(pal.color(QPalette.Base))
    pen = QPen(pal.color(QPalette.Highlight if selected else QPalette.Mid), 2.0 if selected else 1.0)
    if off and not selected:
        pen.setStyle(Qt.DashLine)
    p.setPen(pen)
    p.drawRoundedRect(rect.adjusted(1, 1, -1, -1), RADIUS, RADIUS)
    if focused:
        ring = QPen(pal.color(QPalette.Highlight), 1.0)
        ring.setStyle(Qt.DotLine)
        p.setPen(ring)
        p.setBrush(Qt.NoBrush)
        p.drawRoundedRect(rect.adjusted(4, 4, -4, -4), RADIUS, RADIUS)


def state_colour(pal: QPalette, kind: str) -> QColor:
    if kind == "ready":
        return QColor(theme.c("state_ready"))
    if kind == "check":
        return QColor(theme.c("state_check"))
    if kind == "use":
        return pal.color(QPalette.Text)
    return pal.color(QPalette.Text)            # blocked: the normal text colour beside a cross


def paint_mark(p: QPainter, kind: str, x: float, y: float, pal: QPalette, s: float = MARK):
    """A state mark drawn as a glyph, never colour alone: "ready" a tick, "check" an exclamation mark, "blocked" a
    cross, "use" a filled dot. The word stands beside it (paint_state)."""
    p.save()
    p.setRenderHint(QPainter.Antialiasing, True)
    pen = QPen(state_colour(pal, kind), 2.0)
    pen.setCapStyle(Qt.RoundCap)
    p.setPen(pen)
    if kind == "blocked":
        p.drawLine(QPointF(x + 2, y + 2), QPointF(x + s - 2, y + s - 2))
        p.drawLine(QPointF(x + s - 2, y + 2), QPointF(x + 2, y + s - 2))
    elif kind == "check":
        p.drawLine(QPointF(x + s / 2, y + 1.5), QPointF(x + s / 2, y + s - 5))
        p.drawPoint(QPointF(x + s / 2, y + s - 1.5))
    elif kind == "use":
        p.setPen(Qt.NoPen)
        p.setBrush(state_colour(pal, kind))
        p.drawEllipse(QRectF(x + 3, y + 3, s - 6, s - 6))
    else:
        p.drawLine(QPointF(x + 1.5, y + s / 2 + 0.5), QPointF(x + s / 2 - 1, y + s - 2.5))
        p.drawLine(QPointF(x + s / 2 - 1, y + s - 2.5), QPointF(x + s - 1.5, y + 2.5))
    p.restore()


def wrap(fm: QFontMetrics, text: str, width: float, lines: int) -> str:
    """`text` wrapped to `lines` lines of `width` px, the last one elided."""
    out, cur = [], ""
    words = text.split()
    for i, wd in enumerate(words):
        t = (cur + " " + wd).strip()
        if fm.horizontalAdvance(t) <= width or not cur:
            cur = t
            continue
        if len(out) == lines - 1:
            return "\n".join(out + [fm.elidedText(" ".join([cur] + words[i:]), Qt.ElideRight, int(width))])
        out.append(cur)
        cur = wd
    return "\n".join(out + [cur])


def paint_state(p: QPainter, rect: QRectF, kind: str, text: str, font: QFont, pal: QPalette, lines: int = 2):
    """The state line of a card: the mark, then the words in the state's colour, wrapped to `lines` lines."""
    fm = QFontMetrics(font)
    paint_mark(p, kind, rect.left(), rect.top() + (fm.height() - MARK) / 2.0, pal)
    p.setFont(font)
    p.setPen(state_colour(pal, kind))
    r = rect.adjusted(MARK + 6, 0, 0, 0)
    p.drawText(r, Qt.AlignLeft | Qt.AlignTop | Qt.TextWordWrap, wrap(fm, text, r.width(), lines))


def hint_label(text: str) -> QLabel:
    """One line of help under a panel's controls."""
    lab = QLabel(text)
    lab.setWordWrap(True)
    return lab


def nice_length(max_mm: float) -> float:
    """The largest of 1, 2, 5, 10, 20, 50, ... mm (down to 0.1) that is not longer than max_mm."""
    best = 0.1
    for exp in range(-1, 5):
        for m in (1.0, 2.0, 5.0):
            v = m * 10.0 ** exp
            if v <= max_mm + 1e-12:
                best = max(best, v)
    return best


def mm_text(v: float) -> str:
    """A length in mm as short text with thousands separators: 12, 19.05, 3.2, 1,200."""
    return num_text(v)


def num_text(v: float, places: int = 2) -> str:
    """A number as short text: at most `places` decimals, no trailing zeros, thousands separators (1,445)."""
    s = "{:,.{}f}".format(round(float(v), places), places)
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return "0" if s == "-0" else s


class FlowLayout(QLayout):
    """Lays its items out left to right and wraps them, like words in a paragraph."""

    def __init__(self, parent=None, margin: int = 6, spacing: int = 8):
        super().__init__(parent)
        self._items: List = []
        self.setContentsMargins(margin, margin, margin, margin)
        self.setSpacing(spacing)

    def addItem(self, item):
        self._items.append(item)

    def count(self):
        return len(self._items)

    def itemAt(self, i):
        return self._items[i] if 0 <= i < len(self._items) else None

    def takeAt(self, i):
        return self._items.pop(i) if 0 <= i < len(self._items) else None

    def expandingDirections(self):
        return Qt.Orientation(0)

    def hasHeightForWidth(self):
        return True

    def heightForWidth(self, width):
        return self._do(QRect(0, 0, width, 0), True)

    def setGeometry(self, rect):
        super().setGeometry(rect)
        self._do(rect, False)

    def sizeHint(self):
        return self.minimumSize()

    def minimumSize(self):
        s = QSize()
        for it in self._items:
            s = s.expandedTo(it.minimumSize())
        m = self.contentsMargins()
        return s + QSize(m.left() + m.right(), m.top() + m.bottom())

    def _do(self, rect, test_only):
        m = self.contentsMargins()
        r = rect.adjusted(m.left(), m.top(), -m.right(), -m.bottom())
        x, y, line = r.x(), r.y(), 0
        sp = self.spacing()
        for it in self._items:
            w = it.widget()
            if w is not None and w.isHidden():
                continue
            hint = it.sizeHint()
            if x + hint.width() > r.right() + 1 and line > 0:
                x = r.x()
                y += line + sp
                line = 0
            if not test_only:
                it.setGeometry(QRect(QPoint(x, y), hint))
            x += hint.width() + sp
            line = max(line, hint.height())
        return y + line - rect.y() + m.bottom()


def fixed(widget, w: int, h: int):
    widget.setFixedSize(w, h)
    widget.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
    return widget


class Watcher:
    """Calls `changed()` when `signature()` differs from the last one seen. The main window has no signal for "the
    station or the tool library changed", so a panel compares a cheap signature: on demand (check) and once a
    second while the panel is visible. The timer does nothing else, so an idle window stays idle."""

    def __init__(self, owner, signature: Callable[[], object], changed: Callable[[], None], interval_ms: int = 1000):
        self._sig, self._changed, self._last = signature, changed, None
        self._owner = owner
        self.timer = QTimer(owner)
        self.timer.setInterval(interval_ms)
        self.timer.timeout.connect(self.check)

    def check(self):
        if not self._owner.isVisible():
            self.timer.stop()
            return
        try:
            s = self._sig()
        except Exception:   # noqa: BLE001  (the window is half built or closing: try again later)
            return
        if s != self._last:
            self._last = s
            self._changed()

    def force(self):
        try:
            self._last = self._sig()
        except Exception:   # noqa: BLE001
            self._last = None
        self._changed()

    def start(self):
        self.check()
        if not self.timer.isActive():
            self.timer.start()

    def stop(self):
        self.timer.stop()
