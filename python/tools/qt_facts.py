# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""What the studio window tests see from Qt: platform plug-in, screen, DPI, fonts found, style, and the size the
studio window asks for. Prints only; changes nothing.

    PYTHONPATH=python/src QT_QPA_PLATFORM=offscreen python python/tools/qt_facts.py

Needs PySide6 and the _lithocam core (LITHOCAM_CORE). The studio window is built with no collision cell."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from lithocam.studio import app as A  # noqa: E402

A.offscreen_guard()

from PySide6.QtGui import QFont, QFontDatabase, QFontInfo, QFontMetrics, QGuiApplication  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

app = QApplication.instance() or QApplication([])
print("qt env", {k: v for k, v in sorted(os.environ.items()) if k.startswith("QT")})
print("platform", QGuiApplication.platformName(), "style", app.style().name())
s = app.primaryScreen()
print("screen", s.geometry().getRect(), "available", s.availableGeometry().getRect(), "logical dpi",
      s.logicalDotsPerInch(), "physical dpi", round(s.physicalDotsPerInch(), 1), "device pixel ratio",
      s.devicePixelRatio())
fams = QFontDatabase.families()
print("font families", len(fams), "Segoe UI", "Segoe UI" in fams, "DejaVu Sans", "DejaVu Sans" in fams)
f = app.font()
print("application font", repr(f.family()), f.pointSizeF(), "resolves to", repr(QFontInfo(f).family()))
text = "Post is off: The result has errors"
for ff in (f, QFont("Segoe UI", 9)):
    print("width of", repr(text), "in", repr(ff.family()), ff.pointSizeF(), "pt (resolves to",
          repr(QFontInfo(ff).family()) + "):", QFontMetrics(ff).horizontalAdvance(text), "px")

from lithocam.studio import planner  # noqa: E402

planner.make_backend = lambda station, cells: None
w = A.Studio()
print("studio window, application font: minimum size", w.minimumSizeHint().toTuple())
app.setFont(QFont("Segoe UI", 9))
w2 = A.Studio()
print("studio window, Segoe UI 9: minimum size", w2.minimumSizeHint().toTuple())
w.close()
w2.close()
