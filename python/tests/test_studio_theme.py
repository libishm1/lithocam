# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The colours of the Studio (studio.theme), offscreen: one table, two looks, three modes.

No panel writes a colour of its own (a scan of the sources, then a walk of every widget in both looks); the dark
values keep text and marks at 4.5 to 1 on their ground and the toolpath at 3 to 1 on the 3D ground; the mode is
saved and comes back in a new window; System follows a change of the Windows scheme; switching changes no plan,
no result state and no file, and no size."""
import os
import re
import time
from pathlib import Path

import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
try:
    from lithocam.studio.core import lc  # noqa: F401
except ImportError:
    pytest.skip("_lithocam not built (bindings/); set LITHOCAM_CORE", allow_module_level=True)

from PySide6.QtWidgets import QApplication  # noqa: E402

from lithocam.studio import theme  # noqa: E402

STUDIO = Path(theme.__file__).parent
HEX = re.compile(r"#[0-9a-fA-F]{6}\b|#[0-9a-fA-F]{3}\b")
NAMED = re.compile(r"(?:color|background(?:-color)?)\s*:\s*([a-zA-Z]+)")


def pump(app, t):
    t0 = time.monotonic()
    while time.monotonic() - t0 < t:
        app.processEvents()
        time.sleep(0.01)


@pytest.fixture(scope="module")
def win():
    from lithocam.studio import app as A
    from lithocam.studio import planner, problems_ui
    A.offscreen_guard()
    app = QApplication.instance() or QApplication([])
    old = planner.make_backend
    planner.make_backend = lambda station, cells: None
    theme.set_mode("light")
    w = A.Studio()
    w.resize(1366, 768)
    w.show()
    pump(app, 1.0)
    # rows in the Problems tab, as after a result: a Blocked row and a Check row
    w.problems_panel.show_problems([
        problems_ui.Problem("placeholder", problems_ui.STOPS, None, "The controller generation is not chosen",
                            "Posting KRL is refused until it is chosen."),
        problems_ui.Problem("warning", problems_ui.ADVICE, None, "Worth a look", "No cell I/O definition loaded.")])
    yield app, A, w
    w.close()
    theme.set_mode("light")
    planner.make_backend = old


# ---------------------------------------------------------------- the table
def test_no_panel_writes_a_literal_colour():
    """Every colour of the Studio's panels comes from studio.theme. Allowed: the leftover map's legend swatches,
    whose colours are the map's data (rgb() of each band)."""
    bad = []
    triple = re.compile(r"\(\s*[01]?\.\d+\s*,\s*[01]?\.\d+\s*,\s*[01]?\.\d+\s*\)|\[\s*[01]\.\d+\s*,\s*[01]?\.\d+\s*,"
                        r"\s*[01]?\.\d+\s*\]")
    for f in sorted(STUDIO.glob("*.py")):
        if f.name == "theme.py":
            continue
        for n, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            code = line.split("  #")[0]
            named = [m for m in NAMED.findall(code) if m != "rgb" or "rgb({},{},{})" not in code]
            # a triple of floats near a colour word, unless it is an axis (only 0 and 1: a normal, a direction)
            floats = [t for t in triple.findall(code)
                      if any(float(v) not in (0.0, 1.0) for v in re.findall(r"\d*\.\d+", t))]
            if HEX.search(code) or named or re.search(r"QColor\(\s*\d|QColor\(['\"][a-zA-Z]", code) \
                    or re.search(r"Qt\.(red|green|blue|white|black|yellow|gray|darkGray|lightGray|cyan|magenta)\b",
                                 code):
                bad.append("{}:{}: {}".format(f.name, n, line.strip()))
            elif floats and re.search(r"rgb|col|entity", code, re.I):
                bad.append("{}:{}: {}".format(f.name, n, line.strip()))
    assert not bad, "\n".join(bad)


# the light value of every token at commit 62861b4 (dark mode, before the owner's ruling on the light contrast),
# and the control tokens as Fusion drew them before the Studio drew its controls
LIGHT_62861B4 = {
    "alert": "#ef5350", "alt_base": "#f7f7f7", "axis_x": "#eb4038", "axis_y": "#4ccc4c", "axis_z": "#4c80ff",
    "badge_cancel": "#c62828", "badge_colours": "#455a64", "badge_edit": "#546e7a", "badge_examples": "#5c6bc0",
    "badge_generate": "#ef6c00", "badge_letter": "#ffffff", "badge_part": "#8d6e63", "badge_partial": "#f2b705",
    "badge_planned": "#9aa0a6", "badge_post": "#2e7d32", "badge_process": "#6a1b9a", "badge_results": "#6d4c41",
    "badge_robots": "#546e7a", "badge_scan": "#0277bd", "badge_spindle": "#78909c", "badge_stock": "#f2b705",
    "badge_tcp": "#00897b", "badge_tools": "#455a64", "badge_unknown": "#666666", "badge_view": "#37474f",
    "banner_bg": "#fff3cd", "banner_text": "#664d03", "base": "#ffffff", "bright_text": "#ffffff", "button":
    "#efefef", "button_text": "#000000", "cat_2_5_axis": "#2f9e44", "cat_3_axis": "#1c7ed6", "cat_5_axis":
    "#ae3ec9", "cat_drawing": "#5f3dc4", "cat_finishing": "#c2255c", "cat_holes": "#e8590c", "cat_printing":
    "#0b7285", "cat_robot": "#3d7bd9", "cat_setup": "#6c6f7d", "cat_stone": "#b5651d", "dark": "#9f9f9f",
    "disabled_base": "#efefef", "disabled_highlight": "#919191", "disabled_text": "#bebebe", "edge_boundary":
    "#e63399", "edge_concave": "#4099f2", "edge_convex": "#f28c26", "edge_other": "#b2b2b2", "edge_ridge":
    "#ccbf33", "edge_section": "#73d959", "edge_silhouette": "#999999", "edge_tangent": "#808080", "edge_valley":
    "#33ccb2", "error_border": "#ef5350", "frame_x": "#e63333", "frame_y": "#33cc4c", "frame_z": "#4073ff", "gizmo":
    "#f2f2f2", "gizmo_hot": "#ffd933", "highlight": "#308cc6", "highlighted_text": "#ffffff", "light": "#ffffff",
    "link": "#0000ff", "link_visited": "#ff00ff", "list_check": "#e0a020", "list_error": "#ef5350", "list_none":
    "#9e9e9e", "list_quiet": "#9aa0a6", "list_ready": "#4caf50", "mid": "#b8b8b8", "midlight": "#cacaca",
    "note_error": "#c0392b", "note_muted": "#6c757d", "note_warn": "#b8860b", "path_air": "#7399d9", "path_bad":
    "#ff1a1a", "path_cut": "#ff8c1a", "pick": "#fff21a", "pick_candidate": "#ff40ff", "pick_hover": "#4cffff",
    "pick_lost": "#ff2626", "piece_contact": "#f2a61a", "piece_fails": "#d93326", "piece_ok": "#4cbf59",
    "plot_band": "#ff8c1e", "plot_bg": "#1f2329", "plot_cursor": "#ffffff", "plot_frame": "#555b66", "plot_j1":
    "#e8590c", "plot_j2": "#2f9e44", "plot_j3": "#1c7ed6", "plot_j4": "#ae3ec9", "plot_j5": "#f2b705", "plot_j6":
    "#12b886", "plot_j7": "#868e96", "plot_limit": "#4a505a", "plot_minor": "#2e333b", "plot_text": "#9aa0a6",
    "plot_title": "#e9ecef", "quiet": "#888888", "scan_pick_design": "#33e6ff", "scan_pick_scan": "#ffcc1a",
    "scene_blank": "#8c7359", "scene_cell_box": "#b8bdc7", "scene_cell_cyl": "#333338", "scene_cell_mesh":
    "#b2b2b8", "scene_part": "#d1c7b2", "scene_specular": "#282828", "scene_stock": "#b89970", "scene_stock_edge":
    "#f2d94c", "scene_table": "#6b707a", "shadow": "#767676", "spindle_body": "#c7ccd6", "spindle_flutes":
    "#e6ad33", "spindle_nose": "#4c4c54", "spindle_plate": "#595c66", "spindle_shank": "#9e9ea8", "state_check":
    "#8a4b00", "state_error": "#c62828", "state_ready": "#2e7d32", "text": "#000000", "tooltip_base": "#ffffdc",
    "tooltip_text": "#000000", "view_alert": "#eb2e29", "view_bg": "#262a31", "view_grid": "#5c616b",
    "view_grid_axis": "#80858f", "view_mark": "#ffd933", "window": "#efefef", "window_text": "#000000",
    "control_border": "#ababab", "control_checked": "#308cc6", "control_mark": "#000000", "focus_ring": "#308cc6",
    "scroll_trough": "#dfdfdf", "scroll_handle": "#efefef"}


# tokens added after 62861b4, and the 3D tokens of the ruling "Yes to 3D" (the 3D ground follows the look: the
# light ground is light, the marks on it are darker; the refused moves changed hue, apart from the freed pieces)
ADDED_AFTER = {"scene_dark_link"}
THREE_D = {"view_bg", "view_grid", "view_grid_axis", "path_cut", "path_air", "path_bad", "scene_stock_edge",
           "piece_contact", "piece_ok", "frame_y", "view_mark", "gizmo", "gizmo_hot", "axis_y", "axis_z"}


def test_light_values_change_only_where_the_owner_ruled():
    """The light look is the Studio before the table (Qt Fusion's light palette, the panels' old colours) except
    the tokens of theme.LIGHT_BEFORE: text below 4.5 to 1 and control outlines below 3 to 1, darkened in their
    own hue (owner's ruling 2026-11-23). No other light value changed."""
    import colorsys
    from PySide6.QtGui import QPalette
    from PySide6.QtWidgets import QStyleFactory
    assert QApplication.instance() or QApplication([])
    assert set(theme.TOKENS) == set(LIGHT_62861B4) | ADDED_AFTER
    changed = {t for t in LIGHT_62861B4 if theme.c(t, "light").lower() != LIGHT_62861B4[t]}
    assert changed == set(theme.LIGHT_BEFORE), changed ^ set(theme.LIGHT_BEFORE)

    def hls(col):
        h = col.lstrip("#")
        return colorsys.rgb_to_hls(*(int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)))
    for t, old in theme.LIGHT_BEFORE.items():
        assert LIGHT_62861B4[t] == old.lower(), t
        new = theme.c(t, "light")
        (h0, l0, s0), (h1, l1, s1) = hls(old), hls(new)
        if t not in THREE_D and t != "control_mark":       # the tick: black on white became white on the fill
            assert l1 < l0, t                               # darker
            assert s0 < 0.05 or abs(h0 - h1) * 360 < 6, t   # the same hue (greys stay grey)
    fusion = QStyleFactory.create("Fusion").standardPalette()
    ours = theme.palette("light")
    for role in (QPalette.Window, QPalette.WindowText, QPalette.Base, QPalette.AlternateBase, QPalette.Text,
                 QPalette.Button, QPalette.ButtonText, QPalette.HighlightedText, QPalette.ToolTipBase,
                 QPalette.ToolTipText, QPalette.Mid, QPalette.Midlight, QPalette.Dark, QPalette.Shadow):
        assert ours.color(role).name() == fusion.color(role).name(), role


@pytest.mark.parametrize("look", ["light", "dark"])
def test_contrast_in_both_looks(look):
    """Text and marks at least 4.5 to 1 on their ground; controls, outlines, disabled text, the toolpath and the
    plot lines at least 3 to 1. Ready, Check and Blocked differ by colour and also by their mark and word."""
    low = [(f, g, round(theme.contrast(theme.c(f, look), theme.c(g, look)), 2), need)
           for f, g, need in theme.CONTRAST_PAIRS
           if theme.contrast(theme.c(f, look), theme.c(g, look)) < need]
    assert not low, low
    assert len({theme.c(t, look) for t in ("state_ready", "state_check", "state_error", "text")}) == 4
    assert len({theme.c(t, look) for t in ("list_ready", "list_check", "list_error", "text")}) == 4
    from lithocam.studio import app as A
    marks = {m: A.Studio.MARKS[m][1] for m in ("ready", "check", "blocked")}
    assert len(set(marks.values())) == 3                   # a tick, an exclamation mark, a cross
    assert theme.contrast(theme.c("path_cut", look), theme.c("path_air", look)) > 1.0


def _lab(colour):
    h = colour.lstrip("#")
    v = [int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)]
    v = [x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in v]
    xyz = ((0.4124 * v[0] + 0.3576 * v[1] + 0.1805 * v[2]) / 0.95047, 0.2126 * v[0] + 0.7152 * v[1] + 0.0722 * v[2],
           (0.0193 * v[0] + 0.1192 * v[1] + 0.9505 * v[2]) / 1.08883)
    f = [t ** (1 / 3.0) if t > 0.008856 else 7.787 * t + 16 / 116.0 for t in xyz]
    return 116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])


def _delta_e(a, b):
    return sum((x - y) ** 2 for x, y in zip(_lab(a), _lab(b))) ** 0.5


@pytest.mark.parametrize("look", ["light", "dark"])
def test_the_two_ruled_badges_carry_their_white_letter_and_stay_distinct(look):
    """The amber of the Partial dot and the Stock badge and the grey of the Planned dot are dark enough for a white
    letter (4.5 to 1) and still tell themselves apart: the amber from the orange and brown categories, the grey
    from the Setup grey (colour difference, CIE76 Delta E)."""
    white = theme.c("badge_letter", look)
    for tok in ("badge_partial", "badge_stock", "badge_planned"):
        assert theme.contrast(white, theme.c(tok, look)) >= 4.5, tok
    amber = theme.c("badge_partial", look)
    for other in ("cat_holes", "cat_stone", "badge_generate", "badge_part", "badge_results", "cat_finishing"):
        assert _delta_e(amber, theme.c(other, look)) >= 15, other
    assert _delta_e(theme.c("badge_planned", look), theme.c("cat_setup", look)) >= 10


@pytest.mark.parametrize("look", ["light", "dark"])
def test_every_category_badge_carries_its_white_letter_and_is_in_the_contrast_table(look):
    """The white letters of the category badges (toolbar, Operations chips, card accents) are text: 4.5 to 1 on
    every category colour, and every category pair is in theme.CONTRAST_PAIRS so the table keeps checking them
    (UI skills test F6, 2026-12-05: 2.5-axis was 3.45 to 1, Holes 3.58, Robot 4.17, 3-axis 4.20, Stone 4.34)."""
    white = theme.c("badge_letter", look)
    low = {tok: round(theme.contrast(white, theme.c(tok, look)), 2) for tok in theme.CATEGORY_TOKEN.values()
           if theme.contrast(white, theme.c(tok, look)) < 4.5}
    assert not low, low
    pairs = {(f, g) for f, g, need in theme.CONTRAST_PAIRS if need >= 4.5}
    missing = [tok for tok in theme.CATEGORY_TOKEN.values() if ("badge_letter", tok) not in pairs]
    assert not missing, missing


# ---------------------------------------------------------------- every widget in both looks
def _walk(w, look):
    """The colours the window shows, against the table of `look`. Returns the faults."""
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QPalette
    from PySide6.QtWidgets import QLabel, QListWidget, QTableWidget, QTreeWidget, QTreeWidgetItemIterator, QWidget
    ok = theme.values(look)
    other = theme.values("dark" if look == "light" else "light") - ok       # the other look's own colours
    faults = []

    def check(where, text, data_ok=False):
        for col in HEX.findall(text or ""):
            col = col.lower()
            if col not in ok:
                faults.append((where, col, "stale" if col in other else "not in the table"))
        for name in NAMED.findall(text or ""):
            if name.lower() != "rgb" or not data_ok:
                faults.append((where, name, "named colour"))

    widgets = [w] + w.findChildren(QWidget)
    for x in widgets:
        name = "{}({})".format(type(x).__name__, x.objectName() or x.accessibleName())
        check(name + " style", x.styleSheet())
        check(name + " tooltip", x.toolTip())
        if isinstance(x, QLabel):
            check(name + " text", x.text(), data_ok=x is getattr(w, "leftover_legend", None))
        if x.testAttribute(Qt.WA_SetPalette):
            pal = x.palette()
            for role in (QPalette.WindowText, QPalette.Text, QPalette.Window, QPalette.Base):
                col = pal.color(role).name()
                if col not in ok:
                    faults.append((name + " palette", col, "stale" if col in other else "not in the table"))
        items = []
        if isinstance(x, QListWidget):
            items = [(x.item(k), None) for k in range(x.count())]
        elif isinstance(x, QTreeWidget):
            it = QTreeWidgetItemIterator(x)
            while it.value() is not None:
                items += [(it.value(), c) for c in range(x.columnCount())]
                it += 1
        elif isinstance(x, QTableWidget):
            items = [(x.item(r, c), None) for r in range(x.rowCount()) for c in range(x.columnCount())
                     if x.item(r, c) is not None]
        for item, c in items:
            br = item.foreground() if c is None else item.foreground(c)
            if br.style() != Qt.NoBrush and br.color().name() not in ok:
                faults.append((name + " item", br.color().name(), item.text() if c is None else item.text(c)))
    return faults


def test_every_widget_in_both_looks_takes_its_colours_from_the_table(win):
    app, A, w = win
    from PySide6.QtGui import QPalette
    for look in ("light", "dark", "light"):
        w.set_colour_mode(look, save=False)
        pump(app, 0.3)
        assert theme.effective() == look
        assert app.palette().color(QPalette.Window).name() == theme.c("window", look)
        faults = _walk(w, look)
        assert not faults, (look, faults[:20])
    # the 3D ground follows the look
    w.set_colour_mode("dark", save=False)
    assert w.view.win.defaultFrameGraph().clearColor().name() == theme.c("view_bg", "dark")
    w.set_colour_mode("light", save=False)
    assert w.view.win.defaultFrameGraph().clearColor().name() == theme.c("view_bg", "light")


def _colours(widget):
    img = widget.grab().toImage()
    return {img.pixelColor(x, y).name() for x in range(img.width()) for y in range(img.height())}


def test_controls_have_outlines_and_a_checked_fill(win):
    """Both looks: a check box has an outline in control_border (3 to 1 on its ground); ticked it is filled with
    control_checked and carries the tick in control_mark, so checked and unchecked differ by more than the tick.
    Fields have an outline, a scroll bar handle stands out from its trough. Sizes are the base style's."""
    app, A, w = win
    from PySide6.QtWidgets import QScrollBar, QStyle
    cb = w.operations_panel.fits_box
    was = cb.isChecked()
    try:
        for look in ("light", "dark"):
            w.set_colour_mode(look, save=False)
            pump(app, 0.2)
            assert app.style() is theme._style["proxy"]
            base = theme._style["proxy"].baseStyle()
            for pm in (QStyle.PM_IndicatorWidth, QStyle.PM_ExclusiveIndicatorWidth, QStyle.PM_ScrollBarExtent,
                       QStyle.PM_DefaultFrameWidth):
                assert app.style().pixelMetric(pm) == base.pixelMetric(pm), pm      # painting only
            cb.setChecked(False)
            off = _colours(cb)
            assert theme.c("control_border") in off and theme.c("control_checked") not in off, look
            cb.setChecked(True)
            on = _colours(cb)
            assert theme.c("control_checked") in on and theme.c("control_mark") in on, look
            assert theme.c("control_border") in _colours(w.operations_panel.search), look
            bars = [b for b in w.findChildren(QScrollBar) if b.isVisible() and b.maximum() > 0 and b.height() > 40]
            assert bars, "no scroll bar to look at"
            assert theme.c("scroll_handle") in _colours(bars[0]), look
    finally:
        cb.setChecked(was)
        w.set_colour_mode("light", save=False)


def test_switching_changes_no_plan_no_state_no_file(win, tmp_path, monkeypatch):
    """The look is colours only: the station, the document, every region's state and the undo history stay; no
    file is written (the window keeps no settings here: remember_layout is off)."""
    app, A, w = win
    from lithocam.studio import states as SM
    monkeypatch.chdir(tmp_path)

    def snap():
        regions = [r for r in vars(SM).values() if isinstance(r, type) and hasattr(r, "__members__")]
        st = {}
        for r in regions:
            try:
                st[r.__name__] = str(w.machine.state(r))
            except Exception:   # noqa: BLE001 - not a region of the machine
                pass
        return (w.station.to_json(), st, w._undo.can_undo(), w._undo.can_redo(), w.windowTitle(),
                w.tree.currentItem().text(0) if w.tree.currentItem() else None)
    before = snap()
    assert before[1], "no region states read"
    for m in ("dark", "light", "system", "dark", "light"):
        w.set_colour_mode(m)
        app.processEvents()
        assert snap() == before, m
    assert list(tmp_path.iterdir()) == []


# ---------------------------------------------------------------- the modes
def test_view_menu_and_toolbar_button(win):
    """View > Colours offers System, Light and Dark (one checked); the toolbar button switches Light and Dark."""
    app, A, w = win
    assert [a.text() for a in w.colour_menu.actions()] == ["System", "Light", "Dark"]
    w.colour_actions["dark"].trigger()
    assert theme.mode() == "dark" and w.act_dark.isChecked() and w.colour_actions["dark"].isChecked()
    w.act_dark.trigger()                                    # the button: dark off = light
    assert theme.mode() == "light" and not w.act_dark.isChecked() and w.colour_actions["light"].isChecked()
    w.act_dark.trigger()
    assert theme.mode() == "dark" and w.act_dark.isChecked()
    w.colour_actions["light"].trigger()
    assert theme.mode() == "light" and not w.act_dark.isChecked()


def test_system_follows_a_change_of_the_windows_scheme(win):
    app, A, w = win
    from PySide6.QtGui import QPalette
    w.set_colour_mode("system", save=False)
    theme.scheme_changed("dark")                           # Windows switched to dark while the Studio runs
    app.processEvents()
    assert theme.effective() == "dark" and w.act_dark.isChecked() and w.colour_actions["system"].isChecked()
    assert app.palette().color(QPalette.Base).name() == theme.c("base", "dark")
    theme.scheme_changed("light")
    app.processEvents()
    assert theme.effective() == "light" and not w.act_dark.isChecked()
    w.set_colour_mode("light", save=False)
    theme.scheme_changed("dark")                           # a chosen Light stays light
    assert theme.effective() == "light"
    theme.scheme_changed("light")


def test_the_mode_is_saved_and_comes_back_in_a_new_window(win, tmp_path, monkeypatch):
    app, A, w = win
    from PySide6.QtCore import QSettings
    ini = str(tmp_path / "studio.ini")
    monkeypatch.setattr(A.Studio, "_settings", lambda self: QSettings(ini, QSettings.IniFormat))
    assert w.restore_colour_mode() == "system"             # remember_layout off: System, nothing read
    w.remember_layout = True
    try:
        assert w.restore_colour_mode() == "system"         # nothing saved yet: System
        w.set_colour_mode("dark")
        assert QSettings(ini, QSettings.IniFormat).value(A.Studio.COLOUR_KEY) == "dark"
    finally:
        w.remember_layout = False
    theme.set_mode("light")                                # a new start
    w2 = A.Studio()
    try:
        w2.remember_layout = True                          # as main() sets it for an interactive start
        assert w2.restore_colour_mode() == "dark" and theme.mode() == "dark" and w2.act_dark.isChecked()
        w2.set_colour_mode("system")
        w2.remember_layout = False
        w3 = A.Studio()
        w3.remember_layout = True
        assert w3.restore_colour_mode() == "system"
        w3.remember_layout = False
        w3.close()
    finally:
        w2.close()
        theme.set_mode("light")


def test_sizes_are_the_same_in_both_looks(win):
    """In the system font at 1366 x 768 every dock, toolbar and panel has the same geometry in Light and Dark."""
    app, A, w = win
    from PySide6.QtGui import QFont
    from PySide6.QtWidgets import QDockWidget, QToolBar
    old = app.font()
    app.setFont(QFont("Segoe UI", 9))
    try:
        w.resize(1366, 768)
        pump(app, 0.5)
        # once through both looks first: a change of the palette also lays the toolbars out again in the new font
        # (a change of the application font alone left the Station toolbar as it was in the old font)
        w.set_colour_mode("dark", save=False)
        pump(app, 0.5)
        w.set_colour_mode("light", save=False)
        pump(app, 0.8)

        def geo():
            xs = w.findChildren(QDockWidget) + w.findChildren(QToolBar) + [
                w.view_container, w.why_label, w.post_box, w.operations_panel, w.problems_panel, w.props,
                w.checklist_strip, w.statusBar()]
            return {"{}:{}".format(type(x).__name__, x.objectName()): x.geometry().getRect() for x in xs}
        light = geo()
        w.set_colour_mode("dark", save=False)
        pump(app, 0.8)
        dark = geo()
        diff = {k: (light[k], dark[k]) for k in light if light[k] != dark[k]}
        assert not diff, diff
        w.set_colour_mode("light", save=False)
        pump(app, 0.8)
        assert geo() == light
        cards = w.operations_panel._cards
        for r in range(0, len(cards) - 1, 2):              # the Stone grid: both cards of a row one height
            assert cards[r].height() == cards[r + 1].height()
    finally:
        w.set_colour_mode("light", save=False)
        app.setFont(old)


def test_each_row_of_the_operations_grid_is_one_height(win):
    """The cards of a grid row are level (the columns were staggered when one card needed more lines), also after
    the words of a card change."""
    app, A, w = win
    from lithocam.studio import op_cards_ui as O
    ops = w.operations_panel
    if ops.make_card is None:
        pytest.skip("no card module")
    for cat in ("Stone", "3-axis", "Holes"):
        ops.set_category(cat)
        app.processEvents()
        cards = ops._cards
        assert cards and all(isinstance(c, O.OpCard) for c in cards)
        for r in range(0, len(cards), 2):
            row = cards[r:r + 2]
            h = max(c.natural_height() for c in row)
            assert all(c.height() == h for c in row), (cat, r, [(c.natural_height(), c.height()) for c in row])
    # a card whose words grow takes its row with it
    ops.set_category("Stone")
    app.processEvents()
    cards = ops._cards
    if len(cards) >= 2 and cards[0].compact:
        a, b = cards[0], cards[1]
        kind, words = a.status()
        a.status = lambda: (kind, words + " And a long extra reason that wraps to more lines in the tile." * 2)
        a.set_compact(True, a.width())
        pump(app, 0.1)
        assert a.height() == b.height() == max(a.natural_height(), b.natural_height())
