"""The Studio window always shows the alpha notice (task 101 blinded UI review, 2026-12-08).

0.1.0a3 is a simulation and dry-run alpha. The notice sits in the status bar, in every theme and window size, with the
version read from lithocam.__version__, so it cannot go stale. Offscreen Qt.
"""
import os

import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QLabel  # noqa: E402

import lithocam  # noqa: E402

_app = QApplication.instance() or QApplication([])


def test_the_studio_window_shows_the_alpha_notice_with_the_current_version():
    from lithocam.studio import app as A
    w = A.Studio()
    try:
        badge = w.statusBar().findChild(QLabel, "alpha_badge")
        assert badge is not None
        assert lithocam.__version__ in badge.text()
        assert "simulation" in badge.text().lower() and "dry-run" in badge.text().lower()
        assert not badge.isHidden()
    finally:
        w.close()
