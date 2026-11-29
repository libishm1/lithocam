# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The layout checks of the studio window at one display scale, run in a process of its own (the scale is fixed per
process: QT_SCALE_FACTOR). test_studio_scale.py runs it at 1.0, 1.25 and 1.5 and reads the faults it prints.

    python studio_layout_check.py          prints one JSON line: {"scale": s, "faults": [...], "checked": n}

At each scale the window is set to the logical sizes 1366 x 768 and 1536 x 864 (a 1920 x 1080 display at 125
percent) in Segoe UI 9 pt. Checked:
  * the window fits: its minimum size and its size within the logical size; the 3D view keeps 480 x 420;
  * the Station toolbar: Generate, Post and the Post language in view; the reasons beside Post in view and whole
    up to their first clause;
  * every operation's Properties page: no two of its widgets overlap, no wrapped label is shorter than its text,
    no field runs out of the dock;
  * the progress strip's title after a finished operation shows its first words whole (not "Generat...").
"""
import json
import os
import sys
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_FONT_DPI", "96")
if sys.platform == "win32":
    os.environ.setdefault("QT_QPA_FONTDIR", os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts"))

SIZES = ((1366, 768), (1536, 864))


def main() -> int:
    from PySide6.QtCore import QPoint, QRect, Qt
    from PySide6.QtGui import QFont, QFontDatabase
    from PySide6.QtWidgets import QApplication, QDockWidget, QFormLayout, QLabel, QToolBar
    from lithocam.studio.progress_ui import offscreen_guard
    offscreen_guard()
    app = QApplication.instance() or QApplication([])
    if "Segoe UI" not in set(QFontDatabase.families()) and "Liberation Sans" in set(QFontDatabase.families()):
        QFont.insertSubstitution("Segoe UI", "Liberation Sans")
    app.setFont(QFont("Segoe UI", 9))
    from lithocam.studio import app as A, catalog, planner, program
    planner.make_backend = lambda station, cells: None
    faults, checked = [], 0

    def pump(t):
        t0 = time.monotonic()
        while time.monotonic() - t0 < t:
            app.processEvents()
            time.sleep(0.01)

    w = A.Studio()
    w.robot_panel.jog_check.setChecked(False)
    tb = w.findChild(QToolBar, "Station")
    props = w.findChild(QDockWidget, "Properties")
    for size in SIZES:
        tag = "{}x{}".format(*size)
        w.resize(*size)
        w.show()
        pump(1.0)
        m = w.minimumSizeHint()
        checked += 1
        if m.width() > size[0] or m.height() > size[1] or w.width() > size[0] or w.height() > size[1]:
            faults.append([tag, "window", "minimum {}x{}, size {}x{}".format(m.width(), m.height(), w.width(),
                                                                          w.height())])
        if w.view_container.width() < 480 or w.view_container.height() < 420:
            faults.append([tag, "3D view", "{}x{}".format(w.view_container.width(), w.view_container.height())])
        for name, x in (("Generate", tb.widgetForAction(w.act_generate)), ("Post", tb.widgetForAction(w.act_post)),
                        ("Post language", w.post_box)):
            checked += 1
            if x is None or not x.isVisible() or x.geometry().right() > tb.width():
                faults.append([tag, "toolbar", name + " not in view"])
        w._why_full = "Not posted (krl): the KUKA controller generation is not stated for robot kr120. KR C2 and KR " \
                      "C4 take different KRL."
        w._fit_why_label()
        pump(0.3)
        lab = w.why_label
        checked += 1
        if not lab.isVisible() or lab.geometry().right() > tb.width():
            faults.append([tag, "toolbar", "the reason beside Post is not in view"])
        elif not lab.text().startswith("Not posted (krl):"):
            faults.append([tag, "toolbar", "the reason beside Post is cut inside its first clause: " + lab.text()])
        w._apply_states()
        # every operation's Properties page
        props.raise_()
        pump(0.3)
        sa = props.widget()
        form = w.props.form
        for spec in catalog.BY_ID.values():
            w.props.show_step(program.Step(spec.id, catalog.default_params(spec)))
            pump(float(os.environ.get("LAYOUT_SETTLE", "0")))
            app.processEvents()
            app.processEvents()
            checked += 1
            rects = []
            for r in range(form.rowCount()):
                for role in (QFormLayout.LabelRole, QFormLayout.FieldRole, QFormLayout.SpanningRole):
                    it = form.itemAt(r, role)
                    if it is None or it.widget() is None or not it.widget().isVisible():
                        continue
                    x = it.widget()
                    if any(x is y for _r, _ro, y, _g in rects):
                        continue                      # a spanning row answers for both roles
                    g = QRect(x.mapTo(w.props, QPoint(0, 0)), x.size())
                    rects.append((r, role, x, g))
                    if isinstance(x, QLabel) and x.wordWrap():
                        need = x.heightForWidth(x.width())
                        if x.height() < need - 1:
                            faults.append([tag, "Properties " + spec.id, "label cut: {} px of {} '{}'".format(
                                x.height(), need, x.text()[:40])])
                    right = x.mapTo(sa.viewport(), QPoint(x.width(), 0)).x()
                    if right > sa.viewport().width() + 1:
                        faults.append([tag, "Properties " + spec.id, "out of the dock: row {}".format(r)])
            for i in range(len(rects)):
                for j in range(i + 1, len(rects)):
                    a, b = rects[i][3], rects[j][3]
                    inter = a.intersected(b)
                    if inter.width() > 1 and inter.height() > 1:
                        faults.append([tag, "Properties " + spec.id, "overlap rows {} and {}: '{}' / '{}'".format(
                            rects[i][0], rects[j][0], getattr(rects[i][2], "text", lambda: "")()[:30],
                            getattr(rects[j][2], "text", lambda: "")()[:30])])
        w.props.show_step(None)
        # the progress strip's title after a finished operation
        pg = w.progress_panel
        pg.end(pg.begin("Generate 'Relief'", 8), facts=["8 steps", "5,727 points on the path"])
        pump(0.5)
        checked += 1
        shown = pg.lbl_op.text()
        if pg.lbl_op.isVisible() and not shown.startswith("Generate 'Relief'"):
            faults.append([tag, "progress strip", "title cut to '{}' in {} px".format(shown, pg.lbl_op.width())])
    w.close()
    print(json.dumps({"scale": float(os.environ.get("QT_SCALE_FACTOR", "1")), "dpr": w.devicePixelRatioF(),
                      "faults": faults, "checked": checked}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
