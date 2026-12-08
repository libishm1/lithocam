# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Studio shutdown (offscreen Qt): closing the window stops every worker thread it owns (jog collision check,
Generate) and joins it within the close wait; a thread past the wait is parked, told to stop and waited for before
the process exits, so Qt never destroys a running QThread (integration_diagnosis Q4: exit 134 on WSL)."""
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
from needs_core import needs_core  # noqa: E402

pytestmark = needs_core

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parents[2]


def _pump(app, until, timeout):
    t = time.perf_counter() + timeout
    while time.perf_counter() < t:
        app.processEvents()
        if until():
            return True
        time.sleep(0.01)
    return False


def _finished(th):
    import shiboken6
    return not shiboken6.isValid(th) or th.isFinished()     # a pruned thread was deleted only once finished


def test_close_joins_the_jog_check_and_generate(monkeypatch):
    from PySide6.QtWidgets import QApplication
    from lithocam.studio import app as A
    from lithocam.studio import cam, planner
    from lithocam.worker import pool as wpool
    built, ended, checked, win = [], [], [], []

    def slow_backend(station, cells):        # a native cell build: seconds, not interruptible
        built.append(time.perf_counter())
        time.sleep(1.5)
        ended.append(time.perf_counter())
        return object()
    monkeypatch.setattr(planner, "make_backend", slow_backend)
    # a collision query records whether the window had already told the check to stop
    monkeypatch.setattr(planner, "collides", lambda *a, **k: checked.append(win[0]._jog_worker.cancel.is_set()) and False)
    wpool.shutdown_pool()
    qapp = QApplication.instance() or QApplication([])
    n_orphans = len(A._ORPHANS)
    w = A.Studio()
    win.append(w)
    closed = False
    try:
        w.open_station(str(ROOT / "examples" / "studio" / "temple_relief_kr120.lcs.json"))
        tris = cam.load_part(w.station.part_path, stride=16)
        w.part_tris, w.part = tris, (tris, cam.trimesh(tris))
        w.collisions.setChecked(False)
        w._simulate()
        assert w._threads, "Generate started no worker thread"
        w.robot_panel.jog_check.setChecked(True)
        assert _pump(qapp, lambda: not w._jog_inflight, 30), "the start-up jog check did not answer"
        w._jog_worker._key = w._jog_key = None     # the worker is idle: the next check builds a cell again
        w._jog_send()
        assert _pump(qapp, lambda: len(built) > len(ended), 20), "no jog check is building its cell"
        threads = [th for th, _ in w._threads] + [w._jog_thread] + [th for th, _ in w.modeller._threads]
        assert not all(_finished(th) for th in threads)
        w.close()
        closed = True
        running = [i for i, th in enumerate(threads) if not _finished(th)]
        assert running == [], "threads still running after close: {}".format(running)
        assert w.close_report == {"still_running": []}
        assert len(A._ORPHANS) == n_orphans
        assert not any(checked), "the jog check ran its collision query after the window closed (cancel ignored)"
    finally:
        wpool.shutdown_pool()
        if not closed:
            w.close()


SCRIPT = r"""
import sys, time
from PySide6.QtWidgets import QApplication
from lithocam.studio import app as A, planner
built = []
def slow_backend(station, cells):
    built.append(1)
    time.sleep(3.0)                      # past the close wait below
    return object()
planner.make_backend = slow_backend
qapp = QApplication.instance() or QApplication([])
A.Studio.JOG_CLOSE_WAIT_S = 0.2
w = A.Studio()
t = time.perf_counter() + 30
while not built and time.perf_counter() < t:
    qapp.processEvents()
    time.sleep(0.01)
assert built, "no jog check started"
w.close()
print("REPORT", w.close_report, len(A._ORPHANS), flush=True)
"""


def test_thread_past_close_wait_is_waited_for_at_exit():
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen")
    r = subprocess.run([sys.executable, "-c", SCRIPT], cwd=str(ROOT / "python"), env=env, capture_output=True,
                       text=True, timeout=300)
    assert "REPORT {'still_running': ['JogChecker']} 1" in r.stdout, (r.stdout, r.stderr)
    assert "Destroyed while thread" not in r.stderr, r.stderr
    assert "waiting for worker thread(s) to stop: JogChecker" in r.stderr, r.stderr
    assert r.returncode == 0, (r.returncode, r.stderr[-2000:])
