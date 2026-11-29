# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""SP3 studio (offscreen Qt): Generate returns control at once, shows per-step progress, and Cancel ends it with
nothing changed and no job of it left running in a worker. The event loop's longest gap while Generate runs is
recorded (LITHOCAM_SP3_GAP_LOG names a JSON file to append it to)."""
import json
import os
import time
from pathlib import Path

import pytest
from needs_core import needs_core  # noqa: E402

pytestmark = needs_core

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def _pump(app, until, timeout):
    t = time.perf_counter() + timeout
    while time.perf_counter() < t:
        app.processEvents()
        if until():
            return True
        time.sleep(0.01)
    return False


@pytest.mark.parametrize("workers", ["1", "2"])
def test_generate_returns_at_once_shows_progress_and_cancels(monkeypatch, workers):
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication
    from lithocam.studio import app as A
    from lithocam.studio import cam
    from lithocam.worker import pool as wpool
    monkeypatch.setenv("LITHOCAM_WORKERS", workers)
    wpool.shutdown_pool()
    qapp = QApplication.instance() or QApplication([])
    w = A.Studio()
    root = Path(__file__).resolve().parents[2]
    w.open_station(str(root / "examples" / "studio" / "temple_relief_kr120.lcs.json"))
    tris = cam.load_part(w.station.part_path, stride=16)       # a coarse relief: the test needs a run, not detail
    w.part_tris, w.part = tris, (tris, cam.trimesh(tris))
    w.collisions.setChecked(False)
    gaps, last = [], [time.perf_counter()]

    def tick():
        now = time.perf_counter()
        gaps.append(now - last[0])
        last[0] = now
    timer = QTimer()
    timer.timeout.connect(tick)
    timer.start(20)
    progress = []
    orig = w.statusBar().showMessage
    try:
        t0 = time.perf_counter()
        w._simulate()
        dt = time.perf_counter() - t0
        assert dt < 1.0, "Generate blocked the window for {:.2f} s".format(dt)
        assert w.act_cancel.isEnabled()
        last[0] = time.perf_counter()
        # progress: the Expander's "i/n title" messages reach the status bar

        def seen(pred):
            progress.append(w.statusBar().currentMessage())
            return any(pred(m) for m in progress)
        assert _pump(qapp, lambda: seen(lambda m: "/" in m and m.split("/")[0].strip().isdigit()), 120), \
            "no progress shown"
        n_steps = len(w.station.programs[0].steps)
        assert _pump(qapp, lambda: seen(lambda m: any(m.startswith("{}/".format(k)) for k in range(6, n_steps))),
                     240), "Generate did not reach a CAM step"
        w.act_cancel.trigger()
        t1 = time.perf_counter()
        assert _pump(qapp, lambda: getattr(w, "_expander", None) is None, 120), "Cancel did not end Generate"
        t_cancel = time.perf_counter() - t1
        assert "Generate cancelled" in w.log.toPlainText()
        assert w.expansion is None and not w.act_cancel.isEnabled()
        p = wpool._POOL
        if workers != "1":
            assert p is not None
            assert _pump(qapp, lambda: not any(x.job is not None and x.job.tag[0] == "expand"
                                               for x in p.workers() if x.state != "dead"), 10), \
                "a job of the cancelled Generate still runs in a worker"
        log = os.environ.get("LITHOCAM_SP3_GAP_LOG")
        if log:
            with open(log, "a", encoding="utf-8") as f:
                f.write(json.dumps({"workers": workers, "simulate_return_s": dt, "cancel_s": t_cancel,
                                    "max_gap_s": max(gaps) if gaps else None, "ticks": len(gaps),
                                    "gaps_over_100ms": sum(g > 0.1 for g in gaps)}) + "\n")
    finally:
        timer.stop()
        w.statusBar().showMessage = orig
        wpool.shutdown_pool()
        w.close()
