# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The left column of the studio: a compact "Part to program" strip, and the Operations tab as one grid.

A panel module (studio.panels): attach(window) builds on the window's contract and replaces nothing a user or a
test reaches by name.

    ChecklistStrip     "n of 9 done", nine small marks, "Next: <step>" with its shortcut and a button; a step that
                       needs a look is shown with its reason. "Show all steps" opens the full list (the window's
                       existing list, window.checklist). The nine steps and their conditions stay the window's
                       (window.checklist_rows()).
    OperationsPanel    one row of the category badges (the same badges and order as the Machining toolbar) as a
                       filter, a search box, a "Fits this part" switch, and ONE scrolling grid of cards for the
                       chosen group. It stands in the place of the accordion (window.replace_tab("Operations")); the
                       accordion stays alive as window.palette.

Cards. Another panel module may supply them: window.operations_panel.set_cards(make_card, fits)
    make_card(spec, ok, reason) -> QWidget     a card for catalog.StepSpec `spec`; `ok` False = shown as unavailable
                                               with `reason` in words
    fits(spec) -> (bool, reason)               whether the operation fits the part and the cell on screen
Without one, the grid shows the existing tiles (app.PaletteList: same drag and double click) and a line that says
how many are hidden and why.

Selecting a node in the work tree by hand sets the lower tab: a program or a step shows Operations, the tools node
Tools, the part Model. A selection made by code does not switch tabs.
"""
from __future__ import annotations

from typing import Callable, List, Optional, Tuple

from PySide6.QtCore import QSize, Qt, QTimer
from PySide6.QtWidgets import (QButtonGroup, QCheckBox, QGridLayout, QHBoxLayout, QLabel, QLineEdit, QPushButton,
                               QScrollArea, QToolButton, QVBoxLayout, QWidget)

from . import cam, catalog

# what the button of the next step says, and its shortcut
NEXT_ACTION = {"cell": ("Open the station", ""), "part": ("Load a part", ""), "frame": ("Open the station", ""),
               "stock": ("Open the station", ""), "feeds": ("Open the station", ""), "ops": ("Show operations", ""),
               "gen": ("Generate program", "F5"), "check": ("Show problems", ""), "post": ("Post", "Ctrl+P")}
RULED_KINDS = ("wire_ruled", "disc_ruled")


# ---------------------------------------------------------------- "Part to program" strip
class ChecklistStrip(QWidget):
    """The checklist in three lines. It reads window.checklist_rows() and never decides a step's state."""

    def __init__(self, window):
        super().__init__()
        self.window = window
        self.setObjectName("checklist_strip")
        v = QVBoxLayout(self)
        v.setContentsMargins(6, 4, 6, 4)
        v.setSpacing(4)
        top = QHBoxLayout()
        self.lbl_count = QLabel("")
        f = self.lbl_count.font()
        f.setBold(True)
        self.lbl_count.setFont(f)
        self.lbl_count.setAccessibleName("Steps done")
        top.addWidget(self.lbl_count)
        self.marks: List[QLabel] = []
        from PySide6.QtGui import QFontMetrics
        bold = QLabel().font()
        bold.setBold(True)
        fmb = QFontMetrics(bold)
        # as wide as the widest mark in bold with its trailing space (window.state_html): 14 px cut it at 125 %
        # scaling (UI journeys D12, 2026-12-05: the marks need 16 px)
        mark_w = max(14, max(fmb.horizontalAdvance(g + "  ") for g in ("✔", "✘", "!", "·")) + 2)
        for _ in range(9):
            m = QLabel("")
            m.setFixedWidth(mark_w)
            m.setAlignment(Qt.AlignCenter)
            m.setTextFormat(Qt.RichText)
            self.marks.append(m)
            top.addWidget(m)
        top.addStretch(1)
        self.btn_all = QPushButton("Show all steps")
        self.btn_all.setCheckable(True)
        self.btn_all.setFlat(True)
        self.btn_all.setAccessibleName("Show all nine steps")
        self.btn_all.toggled.connect(self._toggle_all)
        top.addWidget(self.btn_all)
        v.addLayout(top)
        row = QHBoxLayout()
        self.lbl_next = QLabel("")
        self.lbl_next.setTextFormat(Qt.RichText)
        self.lbl_next.setWordWrap(True)
        self.lbl_next.setAccessibleName("Next step")
        row.addWidget(self.lbl_next, 1)
        self.btn_next = QPushButton("")
        self.btn_next.setAccessibleName("Do the next step")
        self.btn_next.clicked.connect(self._go)
        row.addWidget(self.btn_next)
        v.addLayout(row)
        self.lbl_reason = QLabel("")
        self.lbl_reason.setWordWrap(True)
        self.lbl_reason.setAccessibleName("Why the step is not done")
        v.addWidget(self.lbl_reason)
        v.addWidget(window.checklist, 1)              # the full list, on demand
        window.checklist.setVisible(False)
        self._row = None
        window.checklist_changed.connect(self.refresh)
        self.refresh()

    def _toggle_all(self, on: bool) -> None:
        self.window.checklist.setVisible(on)
        self.btn_all.setText("Hide the steps" if on else "Show all steps")
        self._fit_height()
        dock = getattr(self, "dock", None)
        if dock is not None and not dock.isFloating():          # room for the nine lines, and back
            h = 88 + (9 * (self.window.checklist.sizeHintForRow(0) + 1) + 12 if on else 0)
            self.window.resizeDocks([dock], [h], Qt.Vertical)

    def _go(self) -> None:
        r = self._row
        if r is None:
            return
        if r["key"] == "ops":
            self.window.show_tab(self.window.palette)
        elif callable(r.get("jump")):
            r["jump"]()

    def snapshot(self) -> dict:
        """What the strip shows, as text (tests, the evidence manifest)."""
        return {"count": self.lbl_count.text(), "next": self.lbl_next.text(), "button": self.btn_next.text(),
                "reason": self.lbl_reason.text(), "marks": [m.accessibleName() for m in self.marks]}

    def refresh(self) -> None:
        w = self.window
        rows = w.checklist_rows()
        # done = Ready: a step whose condition holds but where Post will ask or refuse (row 8, Check) is not done,
        # as the open list shows it
        done = sum(1 for r in rows if r["mark"] == "ready")
        self.lbl_count.setText("{} of {} done".format(done, len(rows)))
        for m, r in zip(self.marks, rows):
            m.setText(w.state_html(r["mark"], " "))
            m.setAccessibleName("{}: {}".format(r["word"], r["text"]))
            m.setToolTip("{} ({}){}".format(r["text"], r["word"], ": " + r["reason"] if r["reason"] else ""))
        # the step shown: the first that needs a look (amber), else the first not done
        look = next((r for r in rows if r["mark"] == "check"), None)
        nxt = look or next((r for r in rows if not r["state"]), None)
        self._row = nxt
        if nxt is None:
            self.lbl_next.setText(w.state_html("ready", "Ready", "All steps are done."))
            self.btn_next.setVisible(False)
            self.lbl_reason.setText("")
            return
        label, key = NEXT_ACTION.get(nxt["key"], ("Go", ""))
        number, _, name = nxt["text"].partition("  ")
        head = w.state_html("check", "Check") if look is not None else "<b>Next</b>"
        self.lbl_next.setText("{}: {}. {}".format(head, number.strip(), name.strip()))
        self.btn_next.setText(label + (" ({})".format(key) if key else ""))
        self.btn_next.setVisible(True)
        reason = nxt["reason"] if look is not None or nxt["key"] in ("gen", "post") else ""
        if reason.strip().rstrip(".") == self.btn_next.text():     # one next action: the button already says it
            reason = ""
        self.lbl_reason.setText(reason)
        self.lbl_reason.setVisible(bool(self.lbl_reason.text()))
        self._fit_height()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._fit_height()

    def _fit_height(self) -> None:
        """The strip is never lower than its wrapped lines at its width: the reason line is safety text (it names
        the SIMULATION ONLY post) and is never cut. The dock grows with it (its minimum height)."""
        lay = self.layout()
        if lay is None or self.width() <= 0:
            return
        h = lay.totalMinimumSize().height()
        if lay.hasHeightForWidth():
            h = max(h, lay.totalHeightForWidth(self.width()))
        if h != self.minimumHeight():
            self.setMinimumHeight(h)


# ---------------------------------------------------------------- Operations: one filter row, one grid
class OperationsPanel(QWidget):
    def __init__(self, window):
        super().__init__()
        from .app import glyph_icon
        self.window = window
        self.setObjectName("operations_panel")
        self.make_card: Optional[Callable] = None
        self.fits: Optional[Callable] = None
        self.category = ""
        v = QVBoxLayout(self)
        v.setContentsMargins(4, 4, 4, 4)
        v.setSpacing(4)
        badges = QHBoxLayout()
        badges.setSpacing(2)
        self.group = QButtonGroup(self)
        self.group.setExclusive(True)
        self.buttons = {}
        for cat, colour in catalog.CATEGORIES:
            b = QToolButton()
            b.setIcon(glyph_icon(cat[:2], colour, 22))
            b.setIconSize(QSize(22, 22))
            b.setCheckable(True)
            b.setAutoRaise(True)
            b.setToolTip(cat)
            b.setAccessibleName("Operations of the group " + cat)
            b.clicked.connect(lambda *_, c=cat: self.set_category(c))
            self.group.addButton(b)
            self.buttons[cat] = b
            badges.addWidget(b)
        badges.addStretch(1)
        v.addLayout(badges)
        row = QHBoxLayout()
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search operations")
        self.search.setClearButtonEnabled(True)
        self.search.setAccessibleName("Search operations")
        self.search.textChanged.connect(lambda *_: self.refresh())
        row.addWidget(self.search, 1)
        self.fits_box = QCheckBox("Fits this part")
        self.fits_box.setToolTip("Show only the operations that can run on the part and the cell on screen")
        self.fits_box.toggled.connect(lambda *_: self.refresh())
        row.addWidget(self.fits_box)
        v.addLayout(row)
        self.lbl_group = QLabel("")
        f = self.lbl_group.font()
        f.setBold(True)
        self.lbl_group.setFont(f)
        v.addWidget(self.lbl_group)
        self.area = QScrollArea()
        self.area.setWidgetResizable(True)
        v.addWidget(self.area, 1)
        self.lbl_hidden = QLabel("")
        self.lbl_hidden.setWordWrap(True)
        self.lbl_hidden.setAccessibleName("Hidden operations and why")
        v.addWidget(self.lbl_hidden)
        self.shown: List[str] = []                     # ids of the cards in the grid
        self.hidden: List[Tuple[str, str]] = []        # (label, reason) of the cards not shown
        self.grid_widget = None
        # a card module chooses the form of its cards from the grid's width when it makes them (op_cards_ui: the
        # compact form in a narrow dock). The width is not known before the window is shown and changes with the
        # dock: the cards are made again once the width has settled at a new value
        self._built_width = None
        self._reflow = QTimer(self)
        self._reflow.setSingleShot(True)
        self._reflow.setInterval(150)
        self._reflow.timeout.connect(self._reflow_cards)
        window.roadmap_box.toggled.connect(lambda *_: self.refresh())
        window.station_changed.connect(self.refresh)
        first = next((c for c, _ in catalog.CATEGORIES if any(window._ready(s) for s in catalog.steps_in(c))
                      and c not in ("Robot", "Setup")), catalog.CATEGORIES[0][0])
        self.set_category(first)

    # ---- hooks for a card module
    def set_cards(self, make_card: Optional[Callable], fits: Optional[Callable] = None) -> None:
        """make_card(spec, ok, reason) -> QWidget and fits(spec) -> (bool, reason); None = the plain tiles."""
        self.make_card, self.fits = make_card, fits
        self.refresh()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        if self.make_card is not None and self.area.viewport().width() != self._built_width:
            self._reflow.start()

    def _reflow_cards(self) -> None:
        if self.make_card is not None and self.area.viewport().width() != self._built_width:
            self.refresh()

    _cards: List = []

    def _even_rows(self) -> None:
        """Both cards of a grid row get one height (the taller one's): the two columns stay level, not staggered.
        A card that tells its own height (natural_height, row_height) keeps it when its words change."""
        cards = [c for c in self._cards if hasattr(c, "natural_height") and hasattr(c, "set_compact")]
        if len(cards) != len(self._cards):
            return
        for r in range(0, len(cards), 2):
            row = cards[r:r + 2]
            h = max(c.natural_height() for c in row)
            for c in row:
                if c.row_height != h:
                    c.row_height = h
                    c.set_compact(c.compact, c.width())

    def _even_rows_later(self) -> None:
        def even():
            try:
                self._even_rows()
            except RuntimeError:          # the grid was made again meanwhile
                pass
        QTimer.singleShot(0, even)

    def set_category(self, cat: str) -> None:
        if cat not in self.buttons:
            return
        self.category = cat
        self.buttons[cat].setChecked(True)
        self.refresh()

    def fit(self, spec) -> Tuple[bool, str]:
        """Whether an operation can run on what is on screen, and the reason when not."""
        if self.fits is not None:
            try:
                ok, why = self.fits(spec)
                return bool(ok), str(why or "")
            except Exception as e:   # noqa: BLE001 - a card module's rule never breaks the list
                return True, "fit rule failed: {}".format(e)
        w = self.window
        if not w._ready(spec):
            return False, "no toolpath generator yet"
        if spec.id in RULED_KINDS and not w.station.ruled_path:
            return False, "the part has no ruled faces"
        if spec.id in cam.GENERATORS and w.part is None:
            return False, "there is no part"
        return True, ""

    def refresh(self) -> None:
        w = self.window
        text = self.search.text().strip().lower()
        specs = [s for c, _ in catalog.CATEGORIES for s in catalog.steps_in(c)] if text else \
            catalog.steps_in(self.category)
        self.lbl_group.setText("Search: '{}'".format(text) if text else self.category)
        show, hidden = [], []
        for s in specs:
            if text and text not in s.label.lower() and text not in s.id.lower() and text not in (s.doc or "").lower():
                continue
            ok, why = self.fit(s)
            if not w._ready(s) and not w.roadmap_box.isChecked():
                hidden.append((s.label, "no toolpath generator yet (tick Show roadmap)"))
            elif not ok and self.fits_box.isChecked():
                hidden.append((s.label, why))
            else:
                show.append((s, ok, why))
        self.shown, self.hidden = [s.id for s, _, _ in show], hidden
        old = self.area.takeWidget()
        if old is not None:
            old.deleteLater()
        if self.make_card is None:                     # the fallback: the existing tiles, as one grid
            from .app import ROLE, PaletteList
            lst = PaletteList([s for s, _, _ in show])
            lst.itemDoubleClicked.connect(lambda it: w._add_step(it.data(ROLE)))
            for k, (s, ok, why) in enumerate(show):
                if not ok:
                    lst.item(k).setToolTip(lst.item(k).toolTip() + "\nOff: " + why)
                    lst.item(k).setText(s.label + "\nOff: " + why)
            self.grid_widget = lst
            self.area.setWidget(lst)
        else:
            box = QWidget()
            g = QGridLayout(box)
            g.setContentsMargins(2, 2, 2, 2)
            g.setSpacing(6)
            self._cards = []
            for k, (s, ok, why) in enumerate(show):
                try:
                    card = self.make_card(s, ok, why)
                except Exception as e:   # noqa: BLE001
                    card = QLabel("{}\n(card failed: {})".format(s.label, e))
                g.addWidget(card, k // 2, k % 2)
                self._cards.append(card)
                if hasattr(card, "row_changed"):
                    card.row_changed = self._even_rows_later
            g.setRowStretch(len(show) // 2 + 1, 1)
            self.grid_widget = box
            self.area.setWidget(box)
            self._even_rows()
        self._built_width = self.area.viewport().width()
        if not hidden:
            self.lbl_hidden.setText("" if show else "No operation in this group.")
        else:
            reasons = {}
            for label, why in hidden:
                reasons.setdefault(why, []).append(label)
            self.lbl_hidden.setText("{} card{} hidden: ".format(len(hidden), "" if len(hidden) == 1 else "s") + "; ".join(
                "{} ({})".format(", ".join(labels[:3]) + (" and {} more".format(len(labels) - 3) if len(labels) > 3
                                                          else ""), why) for why, labels in reasons.items()))
        self.lbl_hidden.setVisible(bool(self.lbl_hidden.text()))


# ---------------------------------------------------------------- the work tree sets the lower tab
def _tab_for(window, item):
    from .app import ROLE
    if item is None:
        return None
    if item.data(0, ROLE + 1) == "program" or item.data(0, ROLE) is not None:
        return window.palette
    t = item.text(0)
    if t.startswith("Tools ("):
        return window.tools_panel
    if t.startswith("Part:"):
        return window.modeller.panel
    return None


def attach(window) -> dict:
    """The panel contract of studio.panels. Returns {"strip": ChecklistStrip, "operations": OperationsPanel}."""
    from PySide6.QtWidgets import QDockWidget
    strip = ChecklistStrip(window)
    dock = window.findChild(QDockWidget, "Part to program")
    if dock is not None:
        dock.setWidget(strip)
        strip.dock = dock
    window.checklist_strip = strip
    ops = OperationsPanel(window)
    window.replace_tab("Operations", ops, where="objects")
    window.operations_panel = ops
    for cat, button in getattr(window, "_op_buttons", []):          # a toolbar group also sets the filter
        button.menu().aboutToShow.connect(lambda c=cat: ops.set_category(c))

    def by_hand(item, *_):
        tab = _tab_for(window, item)
        if tab is not None and not getattr(window.modeller, "_picking", False):
            window.show_tab(tab)
    window.tree.itemClicked.connect(by_hand)
    window.tree.itemActivated.connect(by_hand)
    window.left_dock_weights = [70, 560, 370]          # checklist strip, work tree, objects (of 1000)
    return {"strip": strip, "operations": ops}


__all__ = ["attach", "ChecklistStrip", "OperationsPanel", "NEXT_ACTION"]
