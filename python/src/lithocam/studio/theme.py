# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The colours of the Studio: one table, two looks.

Every colour the Studio shows comes from TOKENS: the window palette, the state words and marks (Ready, Check,
Blocked), the list and tree texts, the banners, the badges, the plots, the 3D view (ground, grid, toolpath, the
scene) and the HTML fragments of the panels. A panel names a token; it never writes a colour. The light values are
the Studio's look before this module (Qt Fusion's light palette and the colours the panels used), except the
tokens of LIGHT_BEFORE, darkened in their own hue by the owner's rulings of 2026-11-23 and 2026-12-05. In both
looks text and marks are at least 4.5 to 1 on their ground, controls, outlines and graphics at least 3 to 1
(CONTRAST_PAIRS).

Modes (MODES): "system" follows the colour scheme of Windows, also while the Studio runs; "light"; "dark". The
window keeps the choice in the user's settings (Studio.set_colour_mode). Switching changes colours only: no plan,
no result state, no file.

    theme.c("state_ready")          the colour for the look now, "#rrggbb"
    theme.rgb("path_cut")           the same as (r, g, b) floats (the 3D view)
    theme.css(label, "color: {quiet}")   a style sheet that follows the look (re-applied on a change)
    theme.on_change(callback)       called after every change of the look
"""
from __future__ import annotations

import weakref
from typing import Callable, Dict, List, Optional, Tuple

MODES = ("system", "light", "dark")

# name: (light, dark). Light = the look before this table.
TOKENS: Dict[str, Tuple[str, str]] = {
    # the window palette (Qt Fusion light; a dark Fusion palette)
    "window": ("#efefef", "#2b2d31"),
    "window_text": ("#000000", "#e8e8e8"),
    "base": ("#ffffff", "#1f2125"),
    "alt_base": ("#f7f7f7", "#26282c"),
    "tooltip_base": ("#ffffdc", "#3a3d42"),
    "tooltip_text": ("#000000", "#f0f0f0"),
    "text": ("#000000", "#e8e8e8"),
    "button": ("#efefef", "#33363b"),
    "button_text": ("#000000", "#e8e8e8"),
    "bright_text": ("#ffffff", "#ffffff"),
    "light": ("#ffffff", "#4a4d53"),
    "midlight": ("#cacaca", "#3e4146"),
    "mid": ("#b8b8b8", "#5b5f66"),
    "dark": ("#9f9f9f", "#1a1c1f"),
    "shadow": ("#767676", "#0e0f11"),
    "highlight": ("#2b7cb0", "#2c7bbb"),
    "highlighted_text": ("#ffffff", "#ffffff"),
    "link": ("#0000ff", "#8ab4f8"),
    "link_visited": ("#ff00ff", "#c58af9"),
    "disabled_text": ("#8a8a8a", "#7f838a"),
    "disabled_base": ("#efefef", "#26282c"),
    "disabled_highlight": ("#919191", "#4a4d53"),
    # controls: outlines, indicators, focus and scroll bars, drawn by the Studio's style (_controls_style) in both
    # looks (Fusion's own outlines were 2 to 1 in the light look and vanished in the dark one)
    "control_border": ("#8a8a8a", "#8c9199"),   # the outline of a check box, radio button, field, combo, button
    "control_checked": ("#308cc6", "#3d8fd1"),  # a ticked check box or a chosen radio button: filled
    "control_mark": ("#ffffff", "#ffffff"),     # the tick, the dot and the dash on the filled indicator
    "focus_ring": ("#308cc6", "#5aa0e0"),
    "scroll_trough": ("#dfdfdf", "#1f2125"),
    "scroll_handle": ("#7f7f7f", "#7a7f88"),
    # state words and marks (a mark and a word always: never colour alone)
    "state_ready": ("#2e7c32", "#81c784"),
    "state_check": ("#8A4B00", "#ffb74d"),
    "state_error": ("#c62828", "#ef9a9a"),
    # texts of lists and trees (checklist, Issues, work tree)
    "list_ready": ("#357b38", "#81c784"),
    "list_check": ("#8d6514", "#ffca28"),
    "list_error": ("#d81714", "#ef9a9a"),
    "list_quiet": ("#666d74", "#a0a4a8"),
    "list_none": ("#6c6c6c", "#a0a4a8"),
    # quiet notes and the error and warning texts of the Properties pages
    "quiet": ("#6c6c6c", "#a0a4a8"),
    "note_error": ("#c0392b", "#ef9a9a"),
    "note_warn": ("#8d6608", "#e0b84a"),
    "note_muted": ("#666e76", "#a0a4a8"),
    "alert": ("#d81714", "#ef9a9a"),            # contact, errors of the model and the leftover map
    "error_border": ("#d81714", "#ef5350"),
    "banner_bg": ("#fff3cd", "#4d3b00"),        # the amber banner
    "banner_text": ("#664d03", "#ffe08a"),
    # lettered badges (white letters on the colour: the same in both looks)
    "badge_partial": ("#967103", "#967103"),
    "badge_planned": ("#54595f", "#54595f"),
    "badge_unknown": ("#666666", "#666666"),
    "badge_tools": ("#455a64", "#455a64"),
    "badge_edit": ("#546e7a", "#546e7a"),
    "badge_results": ("#6d4c41", "#6d4c41"),
    "badge_part": ("#8d6e63", "#8d6e63"),
    "badge_view": ("#37474f", "#37474f"),
    "badge_examples": ("#5c6bc0", "#5c6bc0"),
    "badge_tcp": ("#00897b", "#00897b"),
    "badge_generate": ("#ef6c00", "#ef6c00"),
    "badge_cancel": ("#c62828", "#c62828"),
    "badge_post": ("#2e7d32", "#2e7d32"),
    "badge_process": ("#6a1b9a", "#6a1b9a"),
    "badge_spindle": ("#78909c", "#78909c"),
    "badge_stock": ("#967103", "#967103"),
    "badge_scan": ("#0277bd", "#0277bd"),
    "badge_colours": ("#455a64", "#455a64"),
    "badge_robots": ("#546e7a", "#546e7a"),
    "badge_letter": ("#ffffff", "#ffffff"),
    # the category colours of the catalog (badges, card accents, path sketches). White badge letters on them are
    # text: 4.5 to 1 (CONTRAST_PAIRS); five were darkened in their own hue on 2026-12-05 (LIGHT_BEFORE)
    "cat_robot": ("#3273d7", "#3273d7"),
    "cat_setup": ("#6c6f7d", "#6c6f7d"),
    "cat_stone": ("#b0621c", "#b0621c"),
    "cat_2_5_axis": ("#28863a", "#28863a"),
    "cat_3_axis": ("#1b78cc", "#1b78cc"),
    "cat_5_axis": ("#ae3ec9", "#ae3ec9"),
    "cat_holes": ("#ca4d0a", "#ca4d0a"),
    "cat_finishing": ("#c2255c", "#c2255c"),
    "cat_printing": ("#0b7285", "#0b7285"),
    "cat_drawing": ("#5f3dc4", "#5f3dc4"),
    # the joint plot (a dark plot in both looks)
    "plot_bg": ("#1f2329", "#16191d"),
    "plot_frame": ("#555b66", "#555b66"),
    "plot_text": ("#9aa0a6", "#a0a4a8"),
    "plot_minor": ("#2e333b", "#2a2e35"),
    "plot_limit": ("#4a505a", "#4a505a"),
    "plot_cursor": ("#ffffff", "#ffffff"),
    "plot_title": ("#e9ecef", "#e9ecef"),
    "plot_band": ("#ff8c1e", "#ff8c1e"),        # drawn at alpha 28
    "plot_j1": ("#e8590c", "#ff7a33"),
    "plot_j2": ("#2f9e44", "#43c05a"),
    "plot_j3": ("#1c7ed6", "#4b9cf0"),
    "plot_j4": ("#ae3ec9", "#c46ae0"),
    "plot_j5": ("#f2b705", "#f2b705"),
    "plot_j6": ("#12b886", "#2bd4a0"),
    "plot_j7": ("#868e96", "#a0a7ae"),
    # the 3D view: ground, grid, toolpath, overlays and the scene
    "view_bg": ("#e4e7eb", "#1b1d21"),
    "view_grid": ("#7d838c", "#6f757e"),
    "view_grid_axis": ("#5f6570", "#80858f"),
    "path_cut": ("#b35600", "#ff8c1a"),
    "path_air": ("#3f6fbf", "#7399d9"),
    "path_bad": ("#b000c8", "#ff4dff"),
    "view_alert": ("#eb2e29", "#eb2e29"),
    "axis_x": ("#eb4038", "#eb4038"),
    "axis_y": ("#2b972b", "#4ccc4c"),
    "axis_z": ("#467cff", "#4c80ff"),
    "gizmo_hot": ("#9f8100", "#ffd933"),
    "gizmo": ("#848484", "#f2f2f2"),
    "scene_specular": ("#282828", "#282828"),
    "scene_cell_mesh": ("#b2b2b8", "#b2b2b8"),
    "scene_cell_box": ("#b8bdc7", "#b8bdc7"),
    "scene_cell_cyl": ("#333338", "#333338"),
    "scene_part": ("#d1c7b2", "#d1c7b2"),
    "scene_table": ("#6b707a", "#6b707a"),
    "scene_stock": ("#b89970", "#b89970"),
    "spindle_plate": ("#595c66", "#595c66"),
    "spindle_body": ("#c7ccd6", "#c7ccd6"),
    "spindle_nose": ("#4c4c54", "#4c4c54"),
    "spindle_shank": ("#9e9ea8", "#9e9ea8"),
    "spindle_flutes": ("#e6ad33", "#e6ad33"),
    "frame_x": ("#e63333", "#e63333"),          # the axes of a frame (work frame, TCP)
    "frame_y": ("#269839", "#33cc4c"),
    "frame_z": ("#4073ff", "#4073ff"),
    "view_mark": ("#9f8100", "#ffd933"),        # the radial mark of the rotary table
    "scene_stock_edge": ("#8a6d00", "#f2d94c"),
    "scene_blank": ("#8c7359", "#8c7359"),
    "pick": ("#fff21a", "#fff21a"),             # picked, hovered, offered and lost items of the Select tab
    "pick_hover": ("#4cffff", "#4cffff"),
    "pick_candidate": ("#ff40ff", "#ff40ff"),
    "pick_lost": ("#ff2626", "#ff2626"),
    "scan_pick_design": ("#33e6ff", "#33e6ff"),  # the point pairs of the scan registration
    "scan_pick_scan": ("#ffcc1a", "#ffcc1a"),
    "scene_dark_link": ("#3a3c42", "#3a3c42"),  # a robot link its file colours near black: shaded
    "piece_fails": ("#d93326", "#d93326"),
    "piece_contact": ("#b4780a", "#f2a61a"),
    "piece_ok": ("#369641", "#4cbf59"),
    # edge kinds of the Select tab (overlays in the 3D view)
    "edge_convex": ("#f28c26", "#f28c26"),
    "edge_concave": ("#4099f2", "#4099f2"),
    "edge_boundary": ("#e63399", "#e63399"),
    "edge_silhouette": ("#999999", "#999999"),
    "edge_ridge": ("#ccbf33", "#ccbf33"),
    "edge_valley": ("#33ccb2", "#33ccb2"),
    "edge_tangent": ("#808080", "#808080"),
    "edge_section": ("#73d959", "#73d959"),
    "edge_other": ("#b2b2b2", "#b2b2b2"),
}

# The light values before the owner's rulings of 2026-11-23: "Fix it" (text below 4.5 to 1 and control outlines
# below 3 to 1 on their ground in the light look), the two badges, and "Yes to 3D" (the 3D ground follows the look:
# a light ground in Light, with the grid, path, stock, piece and axis marks darkened to 3 to 1 on it). Each new value keeps its hue and is darkened only as far as
# needed; the controls were Fusion's own drawing (outline, a black tick, a light handle).
LIGHT_BEFORE: Dict[str, str] = {
    "state_ready": "#2e7d32", "list_ready": "#4caf50", "list_check": "#e0a020", "list_error": "#ef5350",
    "list_quiet": "#9aa0a6", "list_none": "#9e9e9e", "quiet": "#888888", "note_warn": "#b8860b", "note_muted": "#6c757d",
    "alert": "#ef5350",
    "error_border": "#ef5350", "highlight": "#308cc6", "disabled_text": "#bebebe", "control_border": "#ababab",
    "control_mark": "#000000", "scroll_handle": "#efefef", "badge_partial": "#f2b705", "badge_stock": "#f2b705",
    "badge_planned": "#9aa0a6", "axis_y": "#4ccc4c", "axis_z": "#4c80ff", "frame_y": "#33cc4c", "gizmo": "#f2f2f2",
    "gizmo_hot": "#ffd933", "path_air": "#7399d9", "path_bad": "#ff1a1a", "path_cut": "#ff8c1a", "piece_contact":
    "#f2a61a", "piece_ok": "#4cbf59", "scene_stock_edge": "#f2d94c", "view_bg": "#262a31", "view_grid": "#5c616b",
    "view_grid_axis": "#80858f", "view_mark": "#ffd933",
    # owner 2026-12-05 (UI skills test F6): the category badges keep their scheme, darkened in their own hue until
    # the white letter is 4.5 to 1 (they were 4.17, 4.34, 3.45, 4.20 and 3.58 to 1)
    "cat_robot": "#3d7bd9", "cat_stone": "#b5651d", "cat_2_5_axis": "#2f9e44", "cat_3_axis": "#1c7ed6",
    "cat_holes": "#e8590c"}

# pairs the contrast test checks in both looks (foreground, ground, least ratio)
CONTRAST_PAIRS: List[Tuple[str, str, float]] = [
    ("text", "base", 4.5), ("window_text", "window", 4.5), ("button_text", "button", 4.5),
    ("tooltip_text", "tooltip_base", 4.5), ("highlighted_text", "highlight", 4.5), ("link", "base", 4.5),
    ("state_ready", "base", 4.5), ("state_check", "base", 4.5), ("state_error", "base", 4.5),
    ("state_ready", "window", 4.5), ("state_check", "window", 4.5), ("state_error", "window", 4.5),
    ("list_ready", "base", 4.5), ("list_check", "base", 4.5), ("list_error", "base", 4.5),
    ("list_quiet", "base", 4.5), ("list_none", "base", 4.5), ("quiet", "window", 4.5),
    ("list_ready", "window", 4.5), ("list_check", "window", 4.5), ("list_error", "window", 4.5),
    ("list_quiet", "window", 4.5), ("list_none", "window", 4.5), ("quiet", "base", 4.5), ("alert", "base", 4.5),
    ("note_warn", "base", 4.5), ("note_muted", "base", 4.5), ("state_ready", "alt_base", 4.5),
    ("note_error", "window", 4.5), ("note_warn", "window", 4.5), ("note_muted", "window", 4.5),
    ("alert", "window", 4.5), ("banner_text", "banner_bg", 4.5), ("plot_text", "plot_bg", 4.5),
    ("plot_title", "plot_bg", 4.5),
    # controls and indicators (non-text: 3 to 1): outlines on every ground they sit on, the checked fill
    # against the unchecked one, the mark on the fill, the focus ring, the scroll bar handle on its trough
    ("control_border", "window", 3.0), ("control_border", "base", 3.0), ("control_border", "button", 3.0),
    ("control_checked", "base", 3.0), ("control_checked", "window", 3.0), ("control_mark", "control_checked", 3.0),
    ("focus_ring", "window", 3.0), ("focus_ring", "base", 3.0), ("scroll_handle", "scroll_trough", 3.0),
    ("scroll_handle", "window", 3.0), ("error_border", "window", 3.0), ("error_border", "base", 3.0),
    # disabled text (an operation that is off, a greyed field): readable, 3 to 1
    ("disabled_text", "window", 3.0), ("disabled_text", "base", 3.0), ("disabled_text", "button", 3.0),
    # the white letters of the badges the owner ruled on (2026-11-23): text, 4.5 to 1
    ("badge_letter", "badge_partial", 4.5), ("badge_letter", "badge_stock", 4.5),
    ("badge_letter", "badge_planned", 4.5),
    # and on every category badge (toolbar, Operations chips, card accents; 2026-12-05)
    ("badge_letter", "cat_robot", 4.5), ("badge_letter", "cat_setup", 4.5), ("badge_letter", "cat_stone", 4.5),
    ("badge_letter", "cat_2_5_axis", 4.5), ("badge_letter", "cat_3_axis", 4.5), ("badge_letter", "cat_5_axis", 4.5),
    ("badge_letter", "cat_holes", 4.5), ("badge_letter", "cat_finishing", 4.5),
    ("badge_letter", "cat_printing", 4.5), ("badge_letter", "cat_drawing", 4.5),
    # the toolpath, the grid and the overlays on the 3D ground of each look (graphics: 3 to 1)
    ("path_cut", "view_bg", 3.0), ("path_air", "view_bg", 3.0), ("path_bad", "view_bg", 3.0),
    ("view_alert", "view_bg", 3.0), ("view_grid", "view_bg", 3.0), ("view_grid_axis", "view_bg", 3.0),
    ("scene_stock_edge", "view_bg", 3.0), ("piece_fails", "view_bg", 3.0), ("piece_contact", "view_bg", 3.0),
    ("piece_ok", "view_bg", 3.0), ("frame_x", "view_bg", 3.0), ("frame_y", "view_bg", 3.0),
    ("frame_z", "view_bg", 3.0), ("view_mark", "view_bg", 3.0), ("gizmo", "view_bg", 3.0),
    ("gizmo_hot", "view_bg", 3.0), ("axis_x", "view_bg", 3.0), ("axis_y", "view_bg", 3.0),
    ("axis_z", "view_bg", 3.0), ("plot_j1", "plot_bg", 3.0), ("plot_j2", "plot_bg", 3.0),
    ("plot_j3", "plot_bg", 3.0), ("plot_j4", "plot_bg", 3.0), ("plot_j5", "plot_bg", 3.0),
    ("plot_j6", "plot_bg", 3.0), ("plot_j7", "plot_bg", 3.0),
]

_state = {"mode": "system", "scheme": "light"}       # the chosen mode; the scheme Windows reports
_callbacks: List[Callable[[], Optional[Callable[[], None]]]] = []      # references to the callbacks
_styled: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()


# ---------------------------------------------------------------- the table
def mode() -> str:
    return _state["mode"]


def effective() -> str:
    """"light" or "dark": the look shown now."""
    m = _state["mode"]
    return _state["scheme"] if m == "system" else m


def is_dark() -> bool:
    return effective() == "dark"


def c(name: str, look: Optional[str] = None) -> str:
    """The colour of a token for the look now (or `look`), "#rrggbb"."""
    light, dark = TOKENS[name]
    return dark if (look or effective()) == "dark" else light


def rgb(name: str, look: Optional[str] = None) -> Tuple[float, float, float]:
    h = c(name, look).lstrip("#")
    return tuple(int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4))


def values(look: Optional[str] = None) -> set:
    """Every colour of the table for a look, lower case."""
    return {c(n, look).lower() for n in TOKENS}


def css_values() -> Dict[str, str]:
    """{token: colour} for the look now (the fields of a style template)."""
    return {n: c(n) for n in TOKENS}


def luminance(hexcolour: str) -> float:
    h = hexcolour.lstrip("#")
    v = [int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)]
    v = [x / 12.92 if x <= 0.03928 else ((x + 0.055) / 1.055) ** 2.4 for x in v]
    return 0.2126 * v[0] + 0.7152 * v[1] + 0.0722 * v[2]


def contrast(a: str, b: str) -> float:
    """The contrast ratio of two colours (WCAG 2), 1 to 21."""
    la, lb = sorted((luminance(a), luminance(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


CATEGORY_TOKEN = {"Robot": "cat_robot", "Setup": "cat_setup", "Stone": "cat_stone", "2.5-axis": "cat_2_5_axis",
                  "3-axis": "cat_3_axis", "5-axis": "cat_5_axis", "Holes": "cat_holes",
                  "Finishing": "cat_finishing", "Printing": "cat_printing", "Drawing": "cat_drawing"}


def category(name: str) -> str:
    """The colour of a catalog category (the same in both looks)."""
    return c(CATEGORY_TOKEN.get(name, "badge_unknown"))


# ---------------------------------------------------------------- following a change
def _ref(callback):
    """A weak reference to a bound method (the window it belongs to is not kept alive), a plain one otherwise."""
    if hasattr(callback, "__self__") and hasattr(callback, "__func__"):
        return weakref.WeakMethod(callback)
    return lambda: callback


def on_change(callback: Callable[[], None]) -> None:
    _callbacks.append(_ref(callback))


def remove_callback(callback: Callable[[], None]) -> None:
    _callbacks[:] = [r for r in _callbacks if r() is not None and r() != callback]


def css(widget, template: str) -> None:
    """A style sheet with token fields ("color: {quiet}"): applied now and again after every change of the look."""
    _styled[widget] = template
    widget.setStyleSheet(template.format(**css_values()))


_text_coloured: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()
THEME_ROLE = 0x0100 + 50       # Qt.UserRole + 50: the colour token of an item's text (tint())


def text_colour(widget, token: str) -> None:
    """A widget's text colour (palette WindowText) from a token, set again after every change of the look. The
    panels that keep to the palette (no style sheet, studio.cost_look) use it."""
    from PySide6.QtGui import QColor, QPalette
    _text_coloured[widget] = token
    pal = widget.palette()
    pal.setColor(QPalette.WindowText, QColor(c(token)))
    widget.setPalette(pal)


def tint(item, token: str, column: Optional[int] = None) -> None:
    """The text colour of a list, tree or table item from a token. The token stays on the item (THEME_ROLE), so
    the colour follows a change of the look (retint)."""
    from PySide6.QtGui import QBrush, QColor
    b = QBrush(QColor(c(token)))
    if column is None:
        item.setForeground(b)
        item.setData(THEME_ROLE, token)
    else:
        item.setForeground(column, b)
        item.setData(column, THEME_ROLE, token)


def retint(view) -> None:
    """Colour the items of a QListWidget, QTreeWidget or QTableWidget again from their tokens."""
    from PySide6.QtGui import QBrush, QColor
    from PySide6.QtWidgets import QListWidget, QTableWidget, QTreeWidget, QTreeWidgetItemIterator
    if isinstance(view, QListWidget):
        for k in range(view.count()):
            it = view.item(k)
            tok = it.data(THEME_ROLE)
            if tok in TOKENS:
                it.setForeground(QBrush(QColor(c(tok))))
    elif isinstance(view, QTreeWidget):
        itr = QTreeWidgetItemIterator(view)
        while itr.value() is not None:
            it = itr.value()
            for col in range(view.columnCount()):
                tok = it.data(col, THEME_ROLE)
                if tok in TOKENS:
                    it.setForeground(col, QBrush(QColor(c(tok))))
            itr += 1
    elif isinstance(view, QTableWidget):
        for r in range(view.rowCount()):
            for col in range(view.columnCount()):
                it = view.item(r, col)
                tok = it.data(THEME_ROLE) if it is not None else None
                if tok in TOKENS:
                    it.setForeground(QBrush(QColor(c(tok))))


def _unique() -> List[str]:
    """Tokens whose colour in each look belongs to no other token (a text can be turned to the other look)."""
    out = []
    for n, (lt, dk) in TOKENS.items():
        if lt.lower() == dk.lower():
            continue
        if sum(1 for a, _ in TOKENS.values() if a.lower() == lt.lower()) == 1 and \
                sum(1 for _, b in TOKENS.values() if b.lower() == dk.lower()) == 1:
            out.append(n)
    return out


def swap_text(text: str) -> str:
    """A rich text written in one look, in the look shown now: the colours of the tokens that tell their look
    apart (_unique: the state words of the tooltips, for one) take this look's value."""
    look = effective()
    other = "light" if look == "dark" else "dark"
    for n in _unique():
        old, new = c(n, other), c(n, look)
        text = text.replace(old, new).replace(old.lower(), new).replace(old.upper(), new)
    return text


def _changed() -> None:
    from PySide6.QtGui import QColor, QPalette
    for w, t in list(_styled.items()):
        try:
            w.setStyleSheet(t.format(**css_values()))
        except RuntimeError:           # the widget was deleted
            pass
    for w, tok in list(_text_coloured.items()):
        try:
            pal = w.palette()
            pal.setColor(QPalette.WindowText, QColor(c(tok)))
            w.setPalette(pal)
        except RuntimeError:
            pass
    from PySide6.QtWidgets import QApplication, QListWidget, QTableWidget, QTreeWidget
    for w in (QApplication.allWidgets() if QApplication.instance() is not None else []):
        try:
            tip = w.toolTip()
            if "#" in tip:
                w.setToolTip(swap_text(tip))
            if isinstance(w, (QListWidget, QTreeWidget, QTableWidget)):
                retint(w)
            elif w.objectName() == "qt_toolbox_toolboxbutton" and w.parentWidget() is not None:
                w.setPalette(w.parentWidget().palette())     # QToolBox gives its tab buttons a copy of its palette
        except RuntimeError:   # the widget went away meanwhile
            pass
    for r in list(_callbacks):
        if not any(x is r for x in _callbacks):
            continue
        cb = r()
        if cb is None:                 # its owner is gone
            _callbacks[:] = [x for x in _callbacks if x is not r]
            continue
        try:
            cb()
        except RuntimeError:           # its Qt object was deleted
            _callbacks[:] = [x for x in _callbacks if x is not r and x() is not None]


# ---------------------------------------------------------------- Qt
def palette(look: Optional[str] = None):
    """The Qt palette of a look (Fusion's roles from the table)."""
    from PySide6.QtGui import QColor, QPalette
    look = look or effective()
    P, G = QPalette, QPalette.ColorGroup
    pal = QPalette()
    roles = {P.Window: "window", P.WindowText: "window_text", P.Base: "base", P.AlternateBase: "alt_base",
             P.ToolTipBase: "tooltip_base", P.ToolTipText: "tooltip_text", P.Text: "text", P.Button: "button",
             P.ButtonText: "button_text", P.BrightText: "bright_text", P.Light: "light", P.Midlight: "midlight",
             P.Mid: "mid", P.Dark: "dark", P.Shadow: "shadow", P.Highlight: "highlight",
             P.HighlightedText: "highlighted_text", P.Link: "link", P.LinkVisited: "link_visited"}
    for role, tok in roles.items():
        col = QColor(c(tok, look))
        for g in (G.Active, G.Inactive, G.Disabled):
            pal.setColor(g, role, col)
    ph = QColor(c("text", look))
    ph.setAlpha(128)
    for g in (G.Active, G.Inactive, G.Disabled):
        pal.setColor(g, P.PlaceholderText, ph)
    for role in (P.WindowText, P.Text, P.ButtonText):
        pal.setColor(G.Disabled, role, QColor(c("disabled_text", look)))
    pal.setColor(G.Disabled, P.Base, QColor(c("disabled_base", look)))
    pal.setColor(G.Disabled, P.Highlight, QColor(c("disabled_highlight", look)))
    return pal


def system_scheme(app=None) -> str:
    """"dark" or "light": the colour scheme Windows reports (light when Qt cannot tell)."""
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication
    app = app or QApplication.instance()
    try:
        return "dark" if app.styleHints().colorScheme() == Qt.ColorScheme.Dark else "light"
    except Exception:   # noqa: BLE001 - an older Qt: no scheme
        return "light"


def scheme_changed(scheme) -> None:
    """Windows switched its colour scheme (styleHints().colorSchemeChanged): the System mode follows."""
    from PySide6.QtCore import Qt
    name = scheme if isinstance(scheme, str) else ("dark" if scheme == Qt.ColorScheme.Dark else "light")
    if name == _state["scheme"]:
        return
    _state["scheme"] = name
    if _state["mode"] == "system":
        _apply()


_style = {"proxy": None}


def _has(state, flag) -> bool:
    return (state & flag) == flag


def _controls_style(base_name: str):
    """A proxy of the application style that draws the controls from the table in both looks: Fusion draws
    their outlines a shade darker than the window (2 to 1 in the light look; it vanishes on a dark window). Check
    boxes and radio buttons are outlined in control_border, filled with control_checked when on; fields, combos,
    spin boxes and buttons get the control_border outline (focus_ring with the focus); the scroll bar handle is
    scroll_handle on scroll_trough. Only painting changes: every size and metric is the base style's."""
    from PySide6.QtCore import QRect, QRectF, QPointF, Qt
    from PySide6.QtGui import QColor, QPainter, QPen, QPolygonF
    from PySide6.QtWidgets import QProxyStyle, QStyle, QStyleFactory

    S = QStyle

    def outline(p, rect: QRect, colour: str):
        p.save()
        p.setRenderHint(QPainter.Antialiasing, False)
        p.setPen(QPen(QColor(c(colour)), 1))
        p.setBrush(Qt.NoBrush)
        p.drawRect(rect.adjusted(0, 0, -1, -1))
        p.restore()

    def indicator(pe, opt, p):
        on = _has(opt.state, S.State_On)
        part = _has(opt.state, S.State_NoChange)
        enabled = _has(opt.state, S.State_Enabled)
        r = QRect(opt.rect)
        side = min(r.width(), r.height())
        r = QRect(r.x() + (r.width() - side) // 2, r.y() + (r.height() - side) // 2, side, side)
        fill = c("control_checked" if enabled else "disabled_highlight") if (on or part) else c("base")
        border = c("control_border") if enabled else c("disabled_text")
        p.save()
        if pe == S.PE_IndicatorRadioButton:
            p.setRenderHint(QPainter.Antialiasing, True)
            p.setPen(QPen(QColor(border), 1))
            p.setBrush(QColor(fill))
            p.drawEllipse(QRectF(r).adjusted(0.5, 0.5, -0.5, -0.5))
            if on:
                p.setPen(Qt.NoPen)
                p.setBrush(QColor(c("control_mark")))
                d = side * 0.36
                p.drawEllipse(QRectF(r).center(), d / 2, d / 2)
        else:
            p.setRenderHint(QPainter.Antialiasing, False)
            p.setPen(QPen(QColor(border), 1))
            p.setBrush(QColor(fill))
            p.drawRect(r.adjusted(0, 0, -1, -1))
            if on or part:
                p.setRenderHint(QPainter.Antialiasing, True)
                pen = QPen(QColor(c("control_mark")), max(1.5, side / 8.0))
                pen.setCapStyle(Qt.RoundCap)
                pen.setJoinStyle(Qt.RoundJoin)
                p.setPen(pen)
                x, y, w = r.x(), r.y(), float(side)
                if part:
                    p.drawLine(QPointF(x + w * 0.25, y + w / 2), QPointF(x + w * 0.75, y + w / 2))
                else:
                    p.drawPolyline(QPolygonF([QPointF(x + w * 0.22, y + w * 0.52), QPointF(x + w * 0.42, y + w * 0.72),
                                              QPointF(x + w * 0.78, y + w * 0.30)]))
        p.restore()

    class Controls(QProxyStyle):
        def drawPrimitive(self, pe, opt, p, w=None):
            if pe in (S.PE_IndicatorCheckBox, S.PE_IndicatorItemViewItemCheck, S.PE_IndicatorRadioButton):
                indicator(pe, opt, p)
                return
            if pe == S.PE_FrameFocusRect:
                outline(p, opt.rect, "focus_ring")
                return
            super().drawPrimitive(pe, opt, p, w)
            if pe in (S.PE_FrameLineEdit, S.PE_PanelButtonCommand):
                outline(p, opt.rect, "focus_ring" if _has(opt.state, S.State_HasFocus) and
                        pe == S.PE_FrameLineEdit else "control_border")

        def drawComplexControl(self, cc, opt, p, w=None):
            super().drawComplexControl(cc, opt, p, w)
            if cc in (S.CC_ComboBox, S.CC_SpinBox) and getattr(opt, "frame", True):
                outline(p, opt.rect, "focus_ring" if _has(opt.state, S.State_HasFocus) else "control_border")
            elif cc == S.CC_ScrollBar:
                groove = self.subControlRect(cc, opt, S.SC_ScrollBarGroove, w)
                handle = self.subControlRect(cc, opt, S.SC_ScrollBarSlider, w)
                p.save()
                p.fillRect(groove, QColor(c("scroll_trough")))
                if handle.isValid() and not handle.isEmpty():
                    p.setRenderHint(QPainter.Antialiasing, False)
                    p.setPen(Qt.NoPen)
                    p.setBrush(QColor(c("scroll_handle")))
                    p.drawRect(handle.adjusted(2, 2, -2, -2) if min(handle.width(), handle.height()) > 6
                               else handle)
                p.restore()

    return Controls(QStyleFactory.create(base_name))


def _install_style(app) -> None:
    """The Studio's style over the application style, once (sizes stay the base style's)."""
    if _style["proxy"] is not None and app.style() is _style["proxy"]:
        return
    name = app.style().name()
    proxy = _controls_style(name)
    if proxy is None or proxy.baseStyle() is None:
        return
    _style["proxy"] = proxy
    app.setStyle(proxy)


def _apply() -> None:
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance()
    if app is not None:
        _install_style(app)
        app.setPalette(palette())
    _changed()


_connected = {"done": False}


def set_mode(m: str) -> None:
    """Choose the mode: "system", "light" or "dark". The palette and every styled widget follow."""
    if m not in MODES:
        raise ValueError("mode is one of {}".format(", ".join(MODES)))
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance()
    if app is not None and not _connected["done"]:
        _connected["done"] = True
        try:
            app.styleHints().colorSchemeChanged.connect(scheme_changed)
        except Exception:   # noqa: BLE001 - an older Qt: System then means Light
            pass
    if app is not None:
        _state["scheme"] = system_scheme(app)
    _state["mode"] = m
    _apply()


__all__ = ["MODES", "TOKENS", "CONTRAST_PAIRS", "mode", "effective", "is_dark", "c", "rgb", "values", "css",
           "css_values", "contrast", "category", "on_change", "remove_callback", "palette", "set_mode",
           "system_scheme", "scheme_changed", "text_colour", "tint", "retint", "THEME_ROLE"]
