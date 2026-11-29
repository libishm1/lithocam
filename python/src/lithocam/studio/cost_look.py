# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The look of the cost panels (studio.time_ui, studio.problems_ui, studio.ready_ui): state marks, the row card
and the placement helpers.

The panels keep the studio's own look: the standard widgets of the application style, the system font, the
palette's roles (so a dark system theme still works), no style sheet. What they add:
  * every state has a mark and a word (Ready, Check, Blocked), never colour alone. The marks are drawn glyphs: a
    tick, an exclamation mark, a cross. The words are coloured as text: STATE_TEXT;
  * a row says what happened and where, then the facts, then the way forward, and it has a jump;
  * a row is a card with a thin frame in the palette's mid colour; with the keyboard focus the frame is the
    palette's highlight, 2 px. Every row and link is reached with Tab and activates with Enter or Space; marks and
    bars carry accessible names.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDockWidget

from . import theme  # noqa: E402

READY, CHECK, BLOCKED = "ready", "check", "blocked"
ACCEPTED = "accepted"       # a Check row of the problem list the user has looked at and chosen to keep
STATE_WORD = {READY: "Ready", CHECK: "Check", BLOCKED: "Blocked", ACCEPTED: "Accepted"}
# text colours of the state words and marks (4.5 to 1 on a light base); Blocked uses the normal text colour
STATE_TEXT = {READY: "state_ready", CHECK: "state_check", BLOCKED: None}   # tokens of studio.theme
# the least height of a panel's scrolling list. The panels sit in the Output tabs under the 3D view; on a 1366 x 768
# screen the window must fit with the 3D view at its minimum size, so the lists scroll instead of holding the
# Output dock taller (design rules F.8)
SCROLL_MIN_HEIGHT = 16


def state_colour(widget, state: str) -> QtGui.QColor:
    """The colour of a state's word and mark: its token of studio.theme for the look shown (both looks keep 4.5 to
    1 on their ground), the palette's text colour for Blocked."""
    pal = widget.palette()
    c = STATE_TEXT.get(state)
    if c is None:
        return pal.color(QtGui.QPalette.WindowText)
    return QtGui.QColor(theme.c(c))


def state_word_colour(word: QtWidgets.QLabel, state: str) -> None:
    """A state word in its colour (palette WindowText from studio.theme; it follows a change of the look). Blocked
    keeps the normal text colour."""
    tok = STATE_TEXT.get(state)
    if tok is not None:
        theme.text_colour(word, tok)


def esc(text) -> str:
    return str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def label(text: str = "", role: str = "", wrap: bool = False) -> QtWidgets.QLabel:
    """A label in the system font. role: "title" and "group" are bold, "headline" is bold and larger (the one
    headline number of a panel), "pill" is bold in a thin box; anything else is plain."""
    lb = QtWidgets.QLabel(text)
    f = lb.font()
    if role in ("title", "group", "headline", "pill", "word"):
        f.setBold(True)
    if role == "headline":
        f.setPointSizeF(f.pointSizeF() * 1.5)
    lb.setFont(f)
    if role == "pill":
        lb.setFrameShape(QtWidgets.QFrame.Box)
        lb.setMargin(3)
    lb.setProperty("role", role)
    lb.setWordWrap(wrap)
    return lb


def link(text: str) -> QtWidgets.QPushButton:
    """A jump: a flat standard button (Tab reaches it, Enter or Space activates it)."""
    b = QtWidgets.QPushButton(text)
    b.setFlat(True)
    b.setCursor(Qt.PointingHandCursor)
    b.setAutoDefault(False)
    return b


class Mark(QtWidgets.QWidget):
    """The mark of a state, always shown beside its word: a tick (Ready), an exclamation mark (Check), a cross
    (Blocked)."""

    def __init__(self, state: str):
        super().__init__()
        self.state = state
        self.setFixedSize(18, 18)
        self.setAccessibleName(STATE_WORD.get(state, state))

    def paintEvent(self, _e):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        P = QtCore.QPointF
        pen = QtGui.QPen(state_colour(self, self.state), 2.2)
        pen.setCapStyle(Qt.RoundCap)
        pen.setJoinStyle(Qt.RoundJoin)
        p.setPen(pen)
        p.setBrush(Qt.NoBrush)
        if self.state == BLOCKED:
            p.drawLine(P(4.5, 4.5), P(13.5, 13.5))
            p.drawLine(P(13.5, 4.5), P(4.5, 13.5))
        elif self.state == CHECK:
            p.drawLine(P(9, 3.5), P(9, 10.5))
            p.drawLine(P(9, 14.2), P(9, 14.6))
        elif self.state == ACCEPTED:                 # a tick in a ring, in the normal text colour
            p.drawPolyline(QtGui.QPolygonF([P(5.5, 9.5), P(8, 12), P(12.5, 6.5)]))
            pen.setWidthF(1.3)
            p.setPen(pen)
            p.drawEllipse(QtCore.QRectF(1.5, 1.5, 15, 15))
        else:
            p.drawPolyline(QtGui.QPolygonF([P(3.5, 9.5), P(7.5, 13.5), P(14.5, 4.5)]))
        p.end()


class RowCard(QtWidgets.QFrame):
    """One row: mark, what happened and where, the facts, the way forward, a jump and the state word. It takes
    the keyboard focus and activates with Enter, Space or a click."""
    activated = QtCore.Signal()

    def __init__(self, state: str, title: str, where: str = "", fact: str = "", forward: str = "",
                 fixes: str = "", link_text: str = "", icon: QtGui.QIcon = None, second_link: str = ""):
        super().__init__()
        self.state, self.title_text, self.where_text = state, title, where
        self.fact_text, self.forward_text, self.fixes_text, self.link_text = fact, forward, fixes, link_text
        self.setFocusPolicy(Qt.StrongFocus)
        self.setAccessibleName("{}: {}. {}".format(STATE_WORD.get(state, state), title, where))
        row = QtWidgets.QHBoxLayout(self)
        row.setContentsMargins(10, 7, 10, 7)
        row.setSpacing(10)
        row.addWidget(Mark(state), 0, Qt.AlignTop)
        if icon is not None:                      # the studio's lettered badge (app.glyph_icon)
            badge = QtWidgets.QLabel()
            badge.setPixmap(icon.pixmap(18, 18))
            row.addWidget(badge, 0, Qt.AlignTop)
        col = QtWidgets.QVBoxLayout()
        col.setSpacing(2)
        head = label("<b>{}</b>{}".format(esc(title), " &nbsp;{}".format(esc(where)) if where else ""), wrap=True)
        head.setTextFormat(Qt.RichText)
        col.addWidget(head)
        for text in (fact, forward, fixes):
            if text:
                col.addWidget(label(text, wrap=True))
        row.addLayout(col, 1)
        self.link = None
        if link_text:
            self.link = link(link_text)
            self.link.clicked.connect(self.activated.emit)
            row.addWidget(self.link, 0, Qt.AlignTop)
        self.link2 = None                         # a second action of the row; it does not make the jump
        if second_link:
            self.link2 = link(second_link)
            row.addWidget(self.link2, 0, Qt.AlignTop)
        self.word = label(STATE_WORD.get(state, state), "word")
        state_word_colour(self.word, state)
        row.addWidget(self.word, 0, Qt.AlignTop)

    def paintEvent(self, e):
        super().paintEvent(e)
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        pal = self.palette()
        if self.hasFocus():
            p.setPen(QtGui.QPen(pal.color(QtGui.QPalette.Highlight), 2))
        else:
            p.setPen(QtGui.QPen(pal.color(QtGui.QPalette.Mid), 1))
        p.setBrush(Qt.NoBrush)
        p.drawRoundedRect(QtCore.QRectF(self.rect()).adjusted(1, 1, -1, -1), 4, 4)
        p.end()

    def focusInEvent(self, e):
        super().focusInEvent(e)
        self.update()

    def focusOutEvent(self, e):
        super().focusOutEvent(e)
        self.update()

    def mousePressEvent(self, e):
        self.setFocus()
        self.activated.emit()
        super().mousePressEvent(e)

    def keyPressEvent(self, e):
        if e.key() in (Qt.Key_Return, Qt.Key_Enter, Qt.Key_Space):
            self.activated.emit()
        else:
            super().keyPressEvent(e)


def first_sentence(text: str) -> Tuple[str, str]:
    """(the first sentence, the rest) of a plain text."""
    t = (text or "").strip()
    k = t.find(". ")
    return (t, "") if k < 0 else (t[:k + 1], t[k + 2:].strip())


class ProblemCard(QtWidgets.QFrame):
    """One row of the problem list, for a beginner: the mark and the word at the left where the eye starts, a
    short bold title, one sentence of what happened and where; open, the rest of the facts and "How to fix" as a
    numbered list, one action per line, each with the place in the studio and an Open link when the place can be
    opened. Collapsed it shows the title and the first sentence. It takes the keyboard focus; Enter, Space or a
    click makes the row's jump (Show); the More link (or the Right and Left keys) opens and closes it."""
    activated = QtCore.Signal()
    fix_clicked = QtCore.Signal(int)          # the index of the How to fix line whose Open link was used
    toggled = QtCore.Signal(bool)

    def __init__(self, state: str, title: str, where: str = "", fact: str = "", fixes=(), fixes_text: str = "",
                 link_text: str = "Show", icon: QtGui.QIcon = None, second_link: str = "", expanded: bool = False,
                 compact: bool = False):
        super().__init__()
        self.state, self.title_text, self.where_text, self.fact_text = state, title, where, fact
        self.fixes_text, self.link_text = fixes_text, link_text
        self.compact = compact
        self.fix_texts = [str(t) for t, _ in fixes]
        self.selected = False
        self.setFocusPolicy(Qt.StrongFocus)
        word = STATE_WORD.get(state, state)
        self.setAccessibleName("{}: {}. {}".format(word, title, where))
        # the parts
        mark = Mark(state)
        self.word = label(word, "word")
        state_word_colour(self.word, state)
        self.word.setMinimumWidth(QtGui.QFontMetrics(self.word.font()).horizontalAdvance("Accepted") + 2)
        badge = None
        if icon is not None:                                  # the studio's lettered badge of the step
            badge = QtWidgets.QLabel()
            badge.setPixmap(icon.pixmap(18, 18))
        self.head = label("<b>{}</b>".format(esc(title)), wrap=True)
        self.head.setTextFormat(Qt.RichText)
        first, rest = first_sentence(fact)
        self.summary_text = " ".join(t for t in ((where + ".") if where else "", first) if t)
        summary = label(self.summary_text, wrap=True)
        self.detail = QtWidgets.QWidget()
        dl = QtWidgets.QVBoxLayout(self.detail)
        dl.setContentsMargins(0, 2 if not compact else 0, 0, 0)
        dl.setSpacing(2 if not compact else 1)
        if rest:
            dl.addWidget(label(rest, wrap=True))
        self.fix_links: List[Optional[QtWidgets.QPushButton]] = []
        if fixes:
            if not compact:
                dl.addWidget(label("How to fix", "group"))
            for k, (text, can_open) in enumerate(fixes):
                h = QtWidgets.QHBoxLayout()
                h.setSpacing(6)
                lead = "<b>How to fix:</b>&nbsp; " if compact and k == 0 else ""
                line = label("{}{}.&nbsp; {}".format(lead, k + 1, esc(text)), wrap=True)
                line.setTextFormat(Qt.RichText)
                h.addWidget(line, 1)
                b = None
                if can_open:
                    b = link("Open")
                    b.setAccessibleName("Open: " + str(text))
                    b.clicked.connect(lambda _c=False, i=k: self.fix_clicked.emit(i))
                    h.addWidget(b, 0, Qt.AlignTop)
                self.fix_links.append(b)
                dl.addLayout(h)
        if fixes_text:
            dl.addWidget(label(fixes_text, wrap=True))
        self.link = None
        if link_text:
            self.link = link(link_text)
            self.link.clicked.connect(self.activated.emit)
        self.link2 = None                             # a second action of the row; it does not make the jump
        if second_link:
            self.link2 = link(second_link)
        self.toggle = None
        if rest or fixes or fixes_text:
            self.toggle = link("More")
            self.toggle.clicked.connect(lambda: self.set_expanded(not self.expanded))
        links = [x for x in (self.link, self.link2, self.toggle) if x is not None]
        if not compact:
            # mark and word first, then the text column, then the links column
            row = QtWidgets.QHBoxLayout(self)
            row.setContentsMargins(10, 7, 10, 7)
            row.setSpacing(10)
            left = QtWidgets.QHBoxLayout()
            left.setSpacing(4)
            left.addWidget(mark, 0, Qt.AlignTop)
            left.addWidget(self.word, 0, Qt.AlignTop)
            row.addLayout(left)
            if badge is not None:
                row.addWidget(badge, 0, Qt.AlignTop)
            col = QtWidgets.QVBoxLayout()
            col.setSpacing(2)
            col.addWidget(self.head)
            col.addWidget(summary)
            col.addWidget(self.detail)
            col.addStretch(1)                       # the text stays at the top when the links column is taller
            row.addLayout(col, 1)
            right = QtWidgets.QVBoxLayout()
            right.setSpacing(2)
            for x in links:
                right.addWidget(x, 0, Qt.AlignRight)
            right.addStretch(1)
            row.addLayout(right)
        else:
            # a low window: mark, word, title and the links on one line, the text below at the full width
            v = QtWidgets.QVBoxLayout(self)
            v.setContentsMargins(8, 3, 8, 3)
            v.setSpacing(1)
            top = QtWidgets.QHBoxLayout()
            top.setSpacing(6)
            top.addWidget(mark, 0, Qt.AlignTop)
            top.addWidget(self.word, 0, Qt.AlignTop)
            if badge is not None:
                top.addWidget(badge, 0, Qt.AlignTop)
            top.addWidget(self.head, 1)
            for x in links:
                top.addWidget(x, 0, Qt.AlignTop)
            v.addLayout(top)
            v.addWidget(summary)
            v.addWidget(self.detail)
        self.expanded = None
        self.set_expanded(expanded)

    def set_expanded(self, on: bool) -> None:
        on = bool(on) and self.toggle is not None
        if on == self.expanded:
            return
        self.expanded = on
        self.detail.setVisible(on)
        if self.toggle is not None:
            self.toggle.setText("Less" if on else "More")
            self.toggle.setAccessibleName(("Close" if on else "Open") + " the details and How to fix")
        self.toggled.emit(on)

    def set_selected(self, on: bool) -> None:
        if on != self.selected:
            self.selected = on
            self.update()

    def paintEvent(self, e):
        super().paintEvent(e)
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        pal = self.palette()
        if self.hasFocus() or self.selected:
            p.setPen(QtGui.QPen(pal.color(QtGui.QPalette.Highlight), 2))
        else:
            p.setPen(QtGui.QPen(pal.color(QtGui.QPalette.Mid), 1))
        p.setBrush(Qt.NoBrush)
        p.drawRoundedRect(QtCore.QRectF(self.rect()).adjusted(1, 1, -1, -1), 4, 4)
        p.end()

    def focusInEvent(self, e):
        super().focusInEvent(e)
        self.update()

    def focusOutEvent(self, e):
        super().focusOutEvent(e)
        self.update()

    def mousePressEvent(self, e):
        self.setFocus()
        self.activated.emit()
        super().mousePressEvent(e)

    def keyPressEvent(self, e):
        if e.key() in (Qt.Key_Return, Qt.Key_Enter, Qt.Key_Space):
            self.activated.emit()
        elif e.key() == Qt.Key_Right:
            self.set_expanded(True)
        elif e.key() == Qt.Key_Left:
            self.set_expanded(False)
        else:
            super().keyPressEvent(e)


def panel_frame(widget, title: str, help_text: str):
    """A panel's header: the title and one line of help, with room at the right for one headline item. Returns
    (the panel's vertical layout, the header's horizontal layout)."""
    lay = QtWidgets.QVBoxLayout(widget)
    lay.setContentsMargins(8, 6, 8, 6)
    lay.setSpacing(6)
    head = QtWidgets.QHBoxLayout()
    head.setSpacing(10)
    head.addWidget(label(title, "title"))
    # the help wraps: a narrow Output area (a window made 1366 x 768) never has to hold the whole line
    head.addWidget(label(help_text, "help", wrap=True), 1)
    lay.addLayout(head)
    return lay, head


def scroll_column():
    """(scroll area, the vertical layout of its body) for a list of rows."""
    sa = QtWidgets.QScrollArea()
    sa.setWidgetResizable(True)
    sa.setFrameShape(QtWidgets.QFrame.NoFrame)
    sa.setMinimumHeight(SCROLL_MIN_HEIGHT)
    body = QtWidgets.QWidget()
    col = QtWidgets.QVBoxLayout(body)
    col.setContentsMargins(0, 0, 4, 0)
    col.setSpacing(5)
    sa.setWidget(body)
    return sa, col


def clear(layout) -> None:
    while layout.count():
        it = layout.takeAt(0)
        w = it.widget()
        if w is not None:
            w.setParent(None)
            w.deleteLater()


def add_panel(window, title: str, widget, supersedes=None):
    """Put a panel in the window. supersedes: the title of the bottom-area tab this panel takes the place of
    ("Issues"; the tab may read "Issues (3)"), or that tab's widget. When the window has the hook
    `replace_tab(old_title, widget, where="bottom", new_title=None)` (it returns the tab index, -1 when there is no
    such tab) it is used. Otherwise the panel is a new tab of the bottom area (the window's add_tab of the
    studio.panels contract), else a dock in the bottom area beside the Output dock. Returns "replaced", "tab" or
    "dock"."""
    hook = getattr(window, "replace_tab", None)
    old = supersedes
    if old is not None and not isinstance(old, str):             # a widget: the title of its tab, without a count
        tabs = getattr(window, "bottom_tabs", None)
        i = tabs.indexOf(old) if tabs is not None else -1
        old = tabs.tabText(i).split(" (")[0] if i >= 0 else None
    if old and callable(hook):
        try:
            at = hook(old, widget, where="bottom", new_title=title)
            if not isinstance(at, int) or at >= 0:
                return "replaced"
        except Exception:   # noqa: BLE001 - a hook with another signature: fall back to a tab of its own
            pass
    if callable(getattr(window, "add_tab", None)):
        window.add_tab(widget, title, "bottom")
        return "tab"
    d = QDockWidget(title, window)
    d.setObjectName(title)
    d.setWidget(widget)
    window.addDockWidget(Qt.BottomDockWidgetArea, d)
    out = next((x for x in window.findChildren(QDockWidget) if x.objectName() == "Output"), None)
    if out is not None:
        window.tabifyDockWidget(out, d)
    return "dock"


def show_panel(window, widget) -> None:
    """Bring a panel to the front (its tab, or its dock)."""
    p = widget.parentWidget()
    while p is not None:
        if isinstance(p, QtWidgets.QTabWidget) and p.indexOf(widget) >= 0:
            p.setCurrentWidget(widget)
            return
        if isinstance(p, QDockWidget):
            p.show()
            p.raise_()
            return
        if isinstance(p, QtWidgets.QStackedWidget):       # the page stack inside a tab widget
            tabs = p.parentWidget()
            if isinstance(tabs, QtWidgets.QTabWidget) and tabs.indexOf(widget) >= 0:
                tabs.setCurrentWidget(widget)
                return
        p = p.parentWidget()
