# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Qt plumbing of the journeys: waits on Qt events, answers to the studio's dialogs, file dialogs that answer with a
path in the run folder, and window grabs.

No sleep on the GUI thread: every wait runs a QEventLoop that a QTimer checks and ends (the studio's own workers,
signals and timers keep running meanwhile)."""
from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Callable, List, Optional

from PySide6.QtCore import QEventLoop, QTimer
from PySide6.QtWidgets import QApplication, QDialog, QFileDialog, QMessageBox, QWidget


def wait_until(pred: Callable[[], bool], timeout_s: float, poll_ms: int = 50) -> bool:
    """Run the event loop until pred() is true or the time is up. Returns pred()."""
    if pred():
        return True
    loop = QEventLoop()
    deadline = time.monotonic() + timeout_s
    t = QTimer()

    def tick():
        try:
            done = pred()
        except Exception:   # noqa: BLE001 - a predicate that fails ends the wait; the caller reads pred() again
            done = True
        if done or time.monotonic() >= deadline:
            loop.quit()
    t.timeout.connect(tick)
    t.start(poll_ms)
    loop.exec()
    t.stop()
    try:
        return bool(pred())
    except Exception:   # noqa: BLE001
        return False


def settle(ms: int = 200) -> None:
    """Let queued events and short timers run for `ms` (layout passes, deferred refreshes)."""
    loop = QEventLoop()
    QTimer.singleShot(ms, loop.quit)
    loop.exec()


class DialogPilot:
    """Answers the modal dialogs the studio opens while a step runs, as a user would, and records each one.

    rules: [(title regex, button text regex)] tried in order; the first match is clicked. Without a match the
    default answer: "decline" clicks No / Cancel / Close / the escape button, "accept" clicks Yes / OK."""

    def __init__(self, out_dir: Path):
        self.out_dir = Path(out_dir)
        self.rules: List[tuple] = []
        self.default = "decline"
        self.seen: List[dict] = []
        self.timer = QTimer()
        self.timer.timeout.connect(self._poll)
        self.timer.start(150)
        self.prefix = "dialog"

    def set(self, rules=None, default: str = "decline", prefix: str = "dialog") -> None:
        self.rules = list(rules or [])
        self.default = default
        self.prefix = prefix

    def take(self) -> List[dict]:
        out, self.seen = self.seen, []
        return out

    def _poll(self):
        m = QApplication.activeModalWidget()
        if m is None or getattr(m, "_pilot_seen", False) or not isinstance(m, QDialog):
            return
        m._pilot_seen = True
        rec = {"class": type(m).__name__, "title": m.windowTitle()}
        name = "{}_{:02d}.png".format(self.prefix, len(self.seen))
        try:
            m.grab().save(str(self.out_dir / name))
            rec["png"] = name
        except Exception:   # noqa: BLE001
            pass
        click = None
        if isinstance(m, QMessageBox):
            rec["text"] = m.text()
            buttons = m.buttons()
            rec["buttons"] = [b.text() for b in buttons]
            rec["default"] = m.defaultButton().text() if m.defaultButton() else None
            for title_re, button_re in self.rules:
                if re.search(title_re, m.windowTitle()):
                    click = next((b for b in buttons if re.search(button_re, b.text().replace("&", ""))), None)
                    if click is not None:
                        break
            if click is None:
                want = ("No", "Cancel", "Close") if self.default == "decline" else ("Yes", "OK", "Ok")
                click = next((b for b in buttons if b.text().replace("&", "") in want), None)
                if click is None and self.default == "decline":
                    click = m.escapeButton()
                if click is None:
                    click = buttons[0] if buttons else None
            rec["clicked"] = click.text().replace("&", "") if click is not None else None
            self.seen.append(rec)
            if click is not None:
                QTimer.singleShot(100, click.click)
            else:
                QTimer.singleShot(100, m.reject)
        else:
            rec["clicked"] = "reject"
            self.seen.append(rec)
            QTimer.singleShot(100, m.reject)

    def stop(self):
        self.timer.stop()


class FileDialogs:
    """QFileDialog.getSaveFileName / getOpenFileName answered with a path in the run's file folder. The captions are
    recorded (the SIMULATION ONLY check reads them). `open_next` is what the next Open dialog answers."""

    def __init__(self, folder: Path):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.calls: List[dict] = []
        self.open_next: str = ""
        self._old = (QFileDialog.getSaveFileName, QFileDialog.getOpenFileName)
        QFileDialog.getSaveFileName = staticmethod(self._save)
        QFileDialog.getOpenFileName = staticmethod(self._open)

    def _save(self, parent=None, caption="", directory="", filt="", *a, **k):
        name = Path(str(directory or "unnamed")).name or "unnamed"
        fn = self.folder / name
        k_ = 1
        while fn.exists():
            fn = self.folder / "{}_{}{}".format(Path(name).stem, k_, "".join(Path(name).suffixes))
            k_ += 1
        self.calls.append({"kind": "save", "caption": caption, "suggested": str(directory), "answer": str(fn)})
        return str(fn), filt

    def _open(self, parent=None, caption="", directory="", filt="", *a, **k):
        fn, self.open_next = self.open_next, ""
        self.calls.append({"kind": "open", "caption": caption, "answer": fn})
        return fn, filt

    def take(self) -> List[dict]:
        out, self.calls = self.calls, []
        return out

    def restore(self):
        QFileDialog.getSaveFileName, QFileDialog.getOpenFileName = (staticmethod(self._old[0]),
                                                                    staticmethod(self._old[1]))


def grab(window: QWidget, path: Path, visible: bool) -> bool:
    """Save the window to `path`. Visible: from the screen (the 3D view is drawn by the GPU and a widget grab misses
    it). Offscreen: QWidget.grab() (widgets only; NOT visual evidence). True when a file was written."""
    QApplication.processEvents()
    if visible:
        scr = window.screen() or QApplication.primaryScreen()
        g, sg = window.frameGeometry(), scr.geometry()
        pm = scr.grabWindow(0, g.x() - sg.x(), g.y() - sg.y(), g.width(), g.height())
    else:
        pm = window.grab()
    return bool(pm.save(str(path)))


def find_action(menu, text_re: str):
    for a in menu.actions():
        if re.search(text_re, a.text().replace("&", "")):
            return a
    return None


def tool_button(window, text: str):
    from PySide6.QtWidgets import QToolButton
    return next((b for b in window.findChildren(QToolButton) if b.text().replace("&", "") == text), None)


def focus_widget() -> Optional[QWidget]:
    return QApplication.focusWidget()


__all__ = ["wait_until", "settle", "DialogPilot", "FileDialogs", "grab", "find_action", "tool_button",
           "focus_widget"]
