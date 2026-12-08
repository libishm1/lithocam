# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The automatic checks of a journey step. Each returns a list of findings:

    {"check": name, "where": widget path, "detail": what was measured}

Checks (names as they appear in the record):
    clipped_text        a visible QLabel, QAbstractButton or tab whose text needs more room than it has (font metrics
                        against the contents rect; word wrap and rich text aware), or text elided with "..."
    hscroll_dock        a horizontal scroll bar shown inside a dock (the window at the target size)
    min_size            the window's minimum size is larger than the screen it should fit
    exception           a traceback in the log, on stderr, or through sys.excepthook since the step began
    focus_moved         the keyboard focus moved while a background job finished (no user input in between)
    refusal_place       a refusal (Not posted, Generate refused) that shows no place: no field opened, no Problems
                        row in front, nothing beside the button
    sim_only_banner     a SIMULATION ONLY post whose file, Output tab or save dialog lacks the banner
    contrast            visible label or button text below 4.5:1 (3:1 for large text) against its background

The contrast numbers are WCAG 2.x relative luminance ratios computed from the palette after the style sheets are
applied, plus the colours a rich text names inline. They are estimates of what is painted: a widget that paints its
own text (custom paintEvent) is not measured.
"""
from __future__ import annotations

import re
import traceback
from typing import List, Optional, Tuple

from PySide6.QtCore import QRect, Qt
from PySide6.QtGui import QColor, QFontMetrics, QPalette, QTextDocument
from PySide6.QtWidgets import (QAbstractButton, QAbstractScrollArea, QApplication, QCheckBox, QDockWidget, QLabel,
                               QPushButton, QRadioButton, QTabBar, QToolButton, QWidget)

Finding = dict


def _rich(text: str) -> bool:
    from PySide6 import QtGui
    return bool(QtGui.Qt.mightBeRichText(text))


ELLIPSIS = ("…", "...")


# ---------------------------------------------------------------- helpers
def short(text: str, n: int = 60) -> str:
    t = " ".join(str(text).split())
    return t if len(t) <= n else t[:n - 3] + "..."


def plain(text: str) -> str:
    """Rich text as plain text (for the record)."""
    if _rich(text):
        d = QTextDocument()
        d.setHtml(text)
        return d.toPlainText()
    return text


def widget_path(w: QWidget, depth: int = 3) -> str:
    """'Dock title > Class#objectName "text"': enough to find the widget again."""
    parts = []
    x = w.parentWidget()
    dock = None
    while x is not None:
        if isinstance(x, QDockWidget):
            dock = x.windowTitle() or x.objectName()
            break
        x = x.parentWidget()
    me = type(w).__name__ + ("#" + w.objectName() if w.objectName() else "")
    txt = ""
    if hasattr(w, "text") and callable(w.text):
        try:
            txt = plain(w.text())
        except Exception:   # noqa: BLE001
            txt = ""
    if not txt and w.accessibleName():
        txt = w.accessibleName()
    chain = []
    p = w.parentWidget()
    while p is not None and len(chain) < depth - 1 and not isinstance(p, QDockWidget):
        if p.objectName() and not p.objectName().startswith("qt_"):
            chain.append(type(p).__name__ + "#" + p.objectName())
        p = p.parentWidget()
    parts = (["dock '{}'".format(dock)] if dock else []) + list(reversed(chain)) + [me]
    return " > ".join(parts) + (' "{}"'.format(short(txt, 50)) if txt else "")


def shown(w: QWidget) -> bool:
    """Visible on screen with a size (not merely isVisible: a widget behind a toolbar's overflow has no region)."""
    return w.isVisible() and w.width() > 0 and w.height() > 0 and not w.visibleRegion().isEmpty()


def in_scroll_area(w: QWidget) -> bool:
    p = w.parentWidget()
    while p is not None:
        if isinstance(p, QAbstractScrollArea):
            return True
        p = p.parentWidget()
    return False


# ---------------------------------------------------------------- text room
def label_room(lbl: QLabel) -> Tuple[int, int]:
    """(width, height) a QLabel has for its text: the contents rect less margin and indent."""
    cr = lbl.contentsRect()
    m = lbl.margin()
    fm = QFontMetrics(lbl.font())
    indent = lbl.indent()
    if indent < 0:
        indent = fm.horizontalAdvance("x") // 2 if lbl.frameWidth() > 0 else 0
    return cr.width() - 2 * m - indent, cr.height() - 2 * m


def label_need(lbl: QLabel, width: int) -> Tuple[int, int]:
    """(width, height) the label's text needs, given `width` when it wraps."""
    text = lbl.text()
    rich = lbl.textFormat() == Qt.RichText or (lbl.textFormat() == Qt.AutoText and _rich(text))
    if rich or lbl.textFormat() == Qt.MarkdownText:
        d = QTextDocument()
        d.setDefaultFont(lbl.font())
        d.setDocumentMargin(0)
        if lbl.textFormat() == Qt.MarkdownText:
            d.setMarkdown(text)
        else:
            d.setHtml(text)
        if lbl.wordWrap():
            d.setTextWidth(max(width, 1))
            return int(round(d.idealWidth())), int(round(d.size().height()))
        d.setTextWidth(-1)
        return int(round(d.idealWidth())), int(round(d.size().height()))
    fm = QFontMetrics(lbl.font())
    if lbl.wordWrap():
        r = fm.boundingRect(QRect(0, 0, max(width, 1), 100000), int(Qt.TextWordWrap | Qt.AlignLeft | Qt.AlignTop),
                            text)
        return r.width(), r.height()
    lines = text.split("\n")
    w = max(fm.horizontalAdvance(ln) for ln in lines)
    h = fm.height() + (len(lines) - 1) * fm.lineSpacing()
    return w, h


def label_clipped(lbl: QLabel, tol: int = 1) -> Optional[str]:
    """Why the label's text does not fit, or None."""
    text = lbl.text()
    if not text or lbl.pixmap() is not None and not lbl.pixmap().isNull():
        return None
    room_w, room_h = label_room(lbl)
    need_w, need_h = label_need(lbl, room_w)
    out = []
    if need_w > room_w + tol:
        out.append("needs {} px wide, has {}".format(need_w, room_w))
    if need_h > room_h + tol + 1:
        out.append("needs {} px high, has {}".format(need_h, room_h))
    if not out and not in_scroll_area(lbl):
        vis = lbl.visibleRegion().boundingRect()
        if vis.width() + tol < min(need_w, lbl.width()) and vis.width() > 0:
            out.append("cut by its parent: {} of {} px in view".format(vis.width(), min(need_w, lbl.width())))
    t = plain(text).rstrip()
    if t.endswith(ELLIPSIS) and not lbl.wordWrap() and len(t) > 4:
        out.append("elided ({})".format(short(t[-30:], 30)))
    return "; ".join(out) or None


def button_clipped(b: QAbstractButton, tol: int = 1) -> Optional[str]:
    text = b.text().replace("&&", "\0").replace("&", "").replace("\0", "&")
    if not text.strip():
        return None
    if isinstance(b, QToolButton) and b.toolButtonStyle() == Qt.ToolButtonIconOnly:
        return None
    hint = b.sizeHint()
    out = []
    if b.width() + tol < hint.width():
        out.append("{} px wide, its text needs {}".format(b.width(), hint.width()))
    if isinstance(b, (QCheckBox, QRadioButton, QPushButton)) and b.height() + tol < QFontMetrics(b.font()).height():
        out.append("{} px high, the font needs {}".format(b.height(), QFontMetrics(b.font()).height()))
    if text.rstrip().endswith(ELLIPSIS) and len(text) > 30:
        out.append("elided")
    return "; ".join(out) or None


def tabs_elided(tb: QTabBar) -> List[str]:
    out = []
    for i in range(tb.count()):
        if not tb.isTabVisible(i):
            continue
        r, need = tb.tabRect(i), tb.tabSizeHint(i)
        horizontal = tb.shape() in (QTabBar.RoundedNorth, QTabBar.RoundedSouth, QTabBar.TriangularNorth,
                                    QTabBar.TriangularSouth)
        if horizontal and r.width() + 1 < need.width() and tb.elideMode() != Qt.ElideNone:
            out.append("tab '{}' {} px, needs {}".format(tb.tabText(i), r.width(), need.width()))
    # tabs pushed out of view behind the scroll arrows (the bar is narrower than its tabs)
    if tb.count() and tb.usesScrollButtons():
        hidden = [tb.tabText(i) for i in range(tb.count()) if tb.isTabVisible(i)
                  and not tb.rect().contains(tb.tabRect(i))]
        if hidden:
            out.append("tabs out of view behind the scroll arrows: " + ", ".join(hidden))
    return out


def clipped_text(root: QWidget) -> List[Finding]:
    found = []
    for lbl in [root] * isinstance(root, QLabel) + root.findChildren(QLabel):
        if not shown(lbl):
            continue
        why = label_clipped(lbl)
        if why:
            found.append({"check": "clipped_text", "where": widget_path(lbl), "detail": why})
    for b in root.findChildren(QAbstractButton):
        if not shown(b):
            continue
        why = button_clipped(b)
        if why:
            found.append({"check": "clipped_text", "where": widget_path(b), "detail": why})
    for tb in root.findChildren(QTabBar):
        if shown(tb):
            for why in tabs_elided(tb):
                found.append({"check": "clipped_text", "where": widget_path(tb), "detail": why})
    return found


# ---------------------------------------------------------------- layout
def hscroll_in_docks(window: QWidget) -> List[Finding]:
    found = []
    for d in window.findChildren(QDockWidget):
        if not shown(d):
            continue
        for sa in d.findChildren(QAbstractScrollArea):
            sb = sa.horizontalScrollBar()
            if shown(sa) and sb is not None and sb.isVisible() and sb.maximum() > 0:
                found.append({"check": "hscroll_dock", "where": widget_path(sa),
                              "detail": "dock '{}' {} px wide; content {} px wider than its view".format(
                                  d.windowTitle(), d.width(), sb.maximum())})
    return found


def min_size(window: QWidget, screen_w: int, screen_h: int) -> List[Finding]:
    ms = window.minimumSizeHint().expandedTo(window.minimumSize())
    if ms.width() > screen_w or ms.height() > screen_h:
        return [{"check": "min_size", "where": "main window",
                 "detail": "minimum {} x {} > screen {} x {}".format(ms.width(), ms.height(), screen_w, screen_h)}]
    return []


# ---------------------------------------------------------------- errors
TRACE_RE = re.compile(r"Traceback \(most recent call last\)|^\w+Error: |Panel '.+' was skipped", re.M)


def exceptions(log_new: str, stderr_new: str, hooked: List[str]) -> List[Finding]:
    found = []
    for src, text in (("log", log_new), ("stderr", stderr_new)):
        for m in TRACE_RE.finditer(text or ""):
            line = text[m.start():].splitlines()[0] if text[m.start():] else ""
            tail = text[m.start():].strip().splitlines()
            last = next((ln for ln in reversed(tail[:40]) if re.match(r"^\w+(Error|Exception)\b", ln)), line)
            found.append({"check": "exception", "where": src, "detail": short(last, 160)})
            break
    for h in hooked:
        found.append({"check": "exception", "where": "sys.excepthook", "detail": short(h.strip().splitlines()[-1], 160)})
    return found


class ExceptionHook:
    """Records exceptions that reach sys.excepthook (a Python slot that raised in the Qt loop) and
    sys.unraisablehook; passes them on."""

    def __init__(self):
        import sys
        self.seen: List[str] = []
        self._old, self._old_u = sys.excepthook, sys.unraisablehook

        def hook(t, v, tb):
            self.seen.append("".join(traceback.format_exception(t, v, tb)))
            self._old(t, v, tb)

        def uhook(u):
            self.seen.append("unraisable: {!r} in {!r}".format(u.exc_value, u.object))
            self._old_u(u)
        sys.excepthook, sys.unraisablehook = hook, uhook

    def remove(self):
        import sys
        sys.excepthook, sys.unraisablehook = self._old, self._old_u


class Tee:
    """stderr copied into a buffer (and still written to the console)."""

    def __init__(self, stream):
        self.stream, self.buf = stream, []

    def write(self, s):
        self.buf.append(s)
        try:
            if self.stream is not None:
                self.stream.write(s)
        except Exception:   # noqa: BLE001
            pass
        return len(s)

    def flush(self):
        try:
            if self.stream is not None:
                self.stream.flush()
        except Exception:   # noqa: BLE001
            pass

    def text(self) -> str:
        return "".join(self.buf)

    def __getattr__(self, name):
        return getattr(self.stream, name)


# ---------------------------------------------------------------- focus, refusals, SIMULATION ONLY
def focus_name(w: Optional[QWidget]) -> str:
    return "none" if w is None else widget_path(w)


def focus_moved(before: Optional[QWidget], after: Optional[QWidget], what: str) -> List[Finding]:
    if before is None or before is after:
        return []
    return [{"check": "focus_moved", "where": focus_name(after),
             "detail": "focus left {} when {} finished".format(focus_name(before), what)}]


REFUSAL_RE = re.compile(r"^(Not posted\b.*|Generate refused\b.*|.*\brefused:.*)$", re.M)


def refusals(log_new: str) -> List[str]:
    return [m.group(0) for m in REFUSAL_RE.finditer(log_new or "")]


def refusal_place(window, log_new: str) -> Tuple[List[Finding], dict]:
    """A refusal must show where to act: the field opened (window._refusal_opened), the Problems tab in front with a
    row, or the reason beside the button (window.why_label)."""
    lines = refusals(log_new)
    info = {"refusals": [short(x, 200) for x in lines]}
    if not lines:
        return [], info
    opened = bool(getattr(window, "_refusal_opened", False))
    tab = window.bottom_tabs.tabText(window.bottom_tabs.currentIndex()) if hasattr(window, "bottom_tabs") else ""
    pp = getattr(window, "problems_panel", None)
    rows = len(getattr(pp, "cards", []) or []) if pp is not None else 0
    why = window.why_label.text() if hasattr(window, "why_label") and window.why_label.isVisible() else ""
    fw = QApplication.focusWidget()
    info.update({"field_opened": opened, "tab_in_front": tab, "problem_rows": rows, "beside_button": short(why, 120),
                 "focus": focus_name(fw)})
    if opened or (tab.startswith("Problems") and rows > 0) or why.strip():
        return [], info
    return [{"check": "refusal_place", "where": "Post / Generate",
             "detail": "refused with no place shown: " + short(lines[0], 140)}], info


def sim_only_banner(file_text: Optional[str], output_text: str, caption: str, log_new: str) -> List[Finding]:
    out = []
    if file_text is None:
        out.append("no file was written")
    elif "SIMULATION ONLY" not in "\n".join(file_text.splitlines()[:3]):
        out.append("the file's first lines lack SIMULATION ONLY")
    if "SIMULATION ONLY" not in "\n".join(output_text.splitlines()[:5]):
        out.append("the Posted program tab does not start with SIMULATION ONLY")
    if "SIMULATION ONLY" not in caption:
        out.append("the save dialog title lacks SIMULATION ONLY")
    if "SIMULATION ONLY" not in log_new:
        out.append("the log does not say SIMULATION ONLY")
    return [{"check": "sim_only_banner", "where": "Post", "detail": "; ".join(out)}] if out else []


# ---------------------------------------------------------------- contrast
def luminance(c: QColor) -> float:
    def lin(v):
        v = v / 255.0
        return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4
    return 0.2126 * lin(c.red()) + 0.7152 * lin(c.green()) + 0.0722 * lin(c.blue())


def contrast_ratio(a, b) -> float:
    """WCAG 2 contrast ratio of two colours (QColor or '#rrggbb'), 1 to 21."""
    a, b = QColor(a), QColor(b)
    la, lb = sorted((luminance(a), luminance(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


def blend(fg: QColor, bg: QColor) -> QColor:
    """A translucent text colour over its background."""
    a = fg.alphaF()
    if a >= 0.999:
        return QColor(fg.red(), fg.green(), fg.blue())
    return QColor(int(fg.red() * a + bg.red() * (1 - a)), int(fg.green() * a + bg.green() * (1 - a)),
                  int(fg.blue() * a + bg.blue() * (1 - a)))


BG_RE = re.compile(r"background(?:-color)?\s*:\s*(#[0-9a-fA-F]{3,8}|rgba?\([^)]*\)|[a-zA-Z]+)")
FG_RE = re.compile(r"(?<![-\w])color\s*:\s*(#[0-9a-fA-F]{3,8}|rgba?\([^)]*\)|[a-zA-Z]+)")
RICH_FG_RE = re.compile(r"color\s*[:=]\s*['\"]?(#[0-9a-fA-F]{6}|#[0-9a-fA-F]{3})\b")


def _css_colour(s: str) -> Optional[QColor]:
    s = s.strip()
    m = re.match(r"rgba?\(([^)]*)\)", s)
    if m:
        v = [float(x) for x in m.group(1).split(",")]
        c = QColor(int(v[0]), int(v[1]), int(v[2]))
        if len(v) > 3:
            c.setAlphaF(v[3] / 255.0 if v[3] > 1 else v[3])
        return c
    c = QColor(s)
    return c if c.isValid() else None


def background_of(w: QWidget) -> QColor:
    """The colour the widget's text is painted on: the nearest of itself and its parents that fills its
    background (style sheet background, autoFillBackground, a push button's face, a window)."""
    x = w
    while x is not None:
        ss = x.styleSheet() or ""
        m = BG_RE.search(ss)
        if m:
            c = _css_colour(m.group(1))
            if c is not None and c.alpha() > 0:
                return c
        if x is w and isinstance(x, QPushButton) and not x.isFlat():
            return QWidget.palette(x).color(QPalette.Button)
        if x.autoFillBackground() or x.isWindow():
            return QWidget.palette(x).color(x.backgroundRole())
        x = x.parentWidget()
    return QApplication.palette().color(QPalette.Window)


def foreground_of(w: QWidget) -> QColor:
    ss = w.styleSheet() or ""
    m = FG_RE.search(ss)
    if m:
        c = _css_colour(m.group(1))
        if c is not None:
            return c
    return QWidget.palette(w).color(QPalette.Active, w.foregroundRole())


def large_text(w: QWidget) -> bool:
    f = w.font()
    pt = f.pointSizeF() if f.pointSizeF() > 0 else f.pixelSize() * 0.75
    return pt >= 18 or (pt >= 14 and f.bold())


def text_contrast(w: QWidget) -> List[Tuple[str, float, str, str]]:
    """[(what, ratio, fg, bg)] for the widget's text colour and each colour its rich text names."""
    bg = background_of(w)
    fg = blend(foreground_of(w), bg)
    out = [("text", contrast_ratio(fg, bg), fg.name(), bg.name())]
    text = w.text() if hasattr(w, "text") else ""
    if isinstance(text, str) and _rich(text):
        for h in set(RICH_FG_RE.findall(text)):
            c = QColor(h)
            out.append(("rich " + h, contrast_ratio(c, bg), c.name(), bg.name()))
    return out


def contrast(root: QWidget, minimum: float = 4.5, large_minimum: float = 3.0) -> List[Finding]:
    found = []
    widgets = root.findChildren(QLabel) + root.findChildren(QAbstractButton)
    for w in widgets:
        if not shown(w) or not w.isEnabled():
            continue
        text = w.text()
        if not text or not plain(text).strip():
            continue
        if isinstance(w, QToolButton) and w.toolButtonStyle() == Qt.ToolButtonIconOnly:
            continue
        need = large_minimum if large_text(w) else minimum
        for what, ratio, fg, bg in text_contrast(w):
            if ratio + 1e-6 < need:
                found.append({"check": "contrast", "where": widget_path(w),
                              "detail": "{} {} on {}: {:.2f}:1 < {:.1f}:1".format(what, fg, bg, ratio, need)})
    return found


def window_checks(window: QWidget, screen_w: int, screen_h: int) -> List[Finding]:
    """The checks that read only the window as it is: text room, dock scroll bars, minimum size, contrast. A
    visible modal dialog is read too."""
    found = clipped_text(window) + hscroll_in_docks(window) + min_size(window, screen_w, screen_h) + contrast(window)
    m = QApplication.activeModalWidget()
    if m is not None and m is not window:
        found += [dict(f, where="dialog '{}' > {}".format(m.windowTitle(), f["where"]))
                  for f in clipped_text(m) + contrast(m)]
    return found


__all__ = ["clipped_text", "label_clipped", "button_clipped", "hscroll_in_docks", "min_size", "exceptions",
           "ExceptionHook", "Tee", "focus_moved", "refusal_place", "refusals", "sim_only_banner", "contrast",
           "contrast_ratio", "luminance", "background_of", "foreground_of", "text_contrast", "window_checks",
           "widget_path", "plain", "short"]
