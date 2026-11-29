# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Pause logic of tools/gpu_guard.py with injected readings. No GPU, no drive access, no process is suspended."""
import os
import struct
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
import gpu_guard as G  # noqa: E402


def _log(composite_c, sensors_c=(), warn_min=0, crit=0):
    b = bytearray(512)
    b[0] = crit
    struct.pack_into("<H", b, 1, composite_c + 273)
    struct.pack_into("<I", b, 192, warn_min)
    for i, t in enumerate(sensors_c):
        struct.pack_into("<H", b, 200 + 2 * i, t + 273)
    return bytes(b)


def test_parse_nvme_health_reads_kelvin_and_skips_empty_sensors():
    r = G.parse_nvme_health(_log(49, (49, 73)))
    assert r["composite"] == 49.0
    assert r["sensors"] == [49.0, 73.0]
    assert r["max"] == 73.0
    assert r["critical_warning"] == 0


def test_parse_nvme_health_rejects_short_log():
    with pytest.raises(ValueError):
        G.parse_nvme_health(b"\0" * 100)


def test_logic_pauses_on_ssd_alone_and_resumes_only_below_the_lower_level():
    p = G.PauseLogic()                       # GPU 80 / 60, SSD 78 / 65
    assert p.update(55, 70) is None
    assert p.update(55, 78) == "pause"       # SSD at the pause level
    assert "SSD 78 C" in p.reason
    assert p.update(55, 70) is None          # between 65 and 78: stay paused
    assert p.paused
    assert p.update(55, 65.1) is None
    assert p.update(55, 65) == "resume"      # at the resume level
    assert not p.paused


def test_logic_pauses_on_gpu_alone():
    p = G.PauseLogic()
    assert p.update(80, 40) == "pause"
    assert "GPU 80 C" in p.reason
    assert p.update(61, 40) is None
    assert p.update(60, 40) == "resume"


def test_logic_resume_needs_both_devices_cool():
    p = G.PauseLogic()
    assert p.update(81, 79) == "pause"       # both hot
    assert "GPU" in p.reason and "SSD" in p.reason
    assert p.update(55, 79) is None          # GPU cool, SSD still hot
    assert p.update(85, 60) is None          # SSD cool, GPU hot again
    assert p.update(60, 65) == "resume"


def test_logic_unreadable_ssd_is_gpu_only():
    p = G.PauseLogic()
    assert p.update(70, None) is None
    assert p.update(80, None) == "pause"
    assert p.update(60, None) == "resume"


def test_guard_check_blocks_until_ssd_cools_and_counts_waits():
    gpu = iter([50, 50, 50, 50, 50])
    ssd = iter([79, 72, 66, 64, 64])
    sleeps = []
    logs = []
    g = G.Guard(poll_s=2.0, log=logs.append, gpu_reader=lambda: next(gpu), ssd_reader=lambda: next(ssd),
                sleep=sleeps.append)
    waited = g.check()
    assert waited >= 0.0
    assert sleeps == [2.0, 2.0, 2.0]         # read 72, 66, 64 before the SSD is at or below 65
    assert g.max_ssd == 79 and g.max_seen == 50
    assert any("SSD 79 C >= 78 C" in m for m in logs)
    assert not g.logic.paused


def test_guard_check_returns_zero_when_cool():
    g = G.Guard(gpu_reader=lambda: 55.0, ssd_reader=lambda: 49.0, sleep=lambda s: pytest.fail("slept"))
    assert g.check() == 0.0


_XML = """<Events>
<Event xmlns='x'><System><Provider Name='Microsoft-Windows-Hyper-V-Hypervisor'/><EventID>129</EventID>
<TimeCreated SystemTime='2026-11-16T01:15:13.0Z'/></System></Event>
<Event xmlns='x'><System><Provider Name='Microsoft-Windows-FilterManager'/><EventID>11</EventID>
<TimeCreated SystemTime='2026-11-16T01:15:18.0Z'/></System></Event>
<Event xmlns='x'><System><Provider Name='disk'/><EventID Qualifiers='0'>51</EventID>
<TimeCreated SystemTime='2026-11-16T02:00:00.0Z'/></System></Event>
<Event xmlns='x'><System><Provider Name='Ntfs'/><EventID>140</EventID>
<TimeCreated SystemTime='2026-11-16T02:00:01.0Z'/></System></Event>
</Events>"""


def test_disk_error_filter_matches_provider_and_id_only():
    errs = G.disk_errors_since_boot(_XML)
    assert len(errs) == 2
    assert errs[0].startswith("disk 51") and errs[1].startswith("Ntfs 140")
    assert G.disk_errors_since_boot("<Events></Events>") == []


def test_run_refuses_to_start_with_disk_errors(monkeypatch, capsys):
    monkeypatch.setattr(G, "disk_errors_since_boot", lambda: ["disk 51 at 2026-11-16T02:00:00.0Z"])
    monkeypatch.setattr(G, "run", lambda *a, **k: pytest.fail("must not start"))
    assert G.main(["run", "--", "python", "-c", "pass"]) == 3
    assert "refusing to start" in capsys.readouterr().err


class _NoSsd:
    available = False
    drive = None
    route = None

    def __init__(self, *a, **k):
        pass

    def read(self):
        return None


def test_require_ssd_refuses_when_unreadable(monkeypatch, capsys):
    monkeypatch.setattr(G, "disk_errors_since_boot", lambda: [])
    monkeypatch.setattr(G, "SsdProbe", _NoSsd)
    monkeypatch.setattr(G, "run", lambda *a, **k: pytest.fail("must not start"))
    assert G.main(["run", "--require-ssd", "--", "python", "-c", "pass"]) == 4
    assert "not readable" in capsys.readouterr().err


def test_without_ssd_prints_one_warning_and_continues_gpu_only(monkeypatch, capsys):
    seen = {}
    monkeypatch.setattr(G, "disk_errors_since_boot", lambda: [])
    monkeypatch.setattr(G, "SsdProbe", _NoSsd)
    monkeypatch.setattr(G, "run", lambda *a, **k: seen.setdefault("ssd", a[7]) and 0 or 0)
    assert G.main(["run", "--", "python", "-c", "pass"]) == 0
    out = capsys.readouterr().out
    assert out.count("SSD temperature not readable without admin; run the guard from an elevated shell") == 1
    assert seen["ssd"] is None


def test_suspend_reaches_the_child_of_a_launcher(tmp_path):
    """The started PID may be a launcher (a venv python on Windows); the work runs in its child. Suspending must stop
    the child as well, and resuming must start it again."""
    import subprocess
    import sys
    import time
    out = tmp_path / "ticks.txt"
    child = "import time\nwhile True:\n    open({!r}, 'a').write('x')\n    time.sleep(0.05)\n".format(str(out))
    parent = "import subprocess, sys\nsubprocess.run([sys.executable, '-c', {!r}])\n".format(child)
    p = subprocess.Popen([sys.executable, "-c", parent])
    try:
        t0 = time.time()
        while not (out.exists() and out.stat().st_size > 3):
            assert time.time() - t0 < 30
            time.sleep(0.05)
        assert G._descendants(p.pid)
        G._suspend(p.pid, True)
        time.sleep(0.3)
        a = out.stat().st_size
        time.sleep(0.6)
        assert out.stat().st_size == a
        G._suspend(p.pid, False)
        time.sleep(0.6)
        assert out.stat().st_size > a
    finally:
        for c in G._descendants(p.pid):
            subprocess.run(["taskkill", "/F", "/PID", str(c)] if sys.platform == "win32" else ["kill", "-9", str(c)],
                           capture_output=True)
        p.kill()


# ---------------------------------------------------------------- Linux and macOS (docs/PLATFORMS.md)
@pytest.mark.skipif(os.name == "nt", reason="fake sysfs needs symlinks and ':' in file names")
def test_linux_sysfs_route_reads_the_nvme_hwmon_of_the_volume(tmp_path):
    sysfs = tmp_path / "sys"
    ctrl = sysfs / "devices" / "pci0000:00" / "0000:00:01.0" / "nvme" / "nvme0"
    part = ctrl / "nvme0n1" / "nvme0n1p2"
    part.mkdir(parents=True)
    hw = ctrl / "hwmon3"
    hw.mkdir()
    (hw / "temp1_input").write_text("45850\n")
    (hw / "temp2_input").write_text("52850\n")
    (sysfs / "dev" / "block").mkdir(parents=True)
    os.symlink(str(part), str(sysfs / "dev" / "block" / "259:2"))
    h = G.nvme_hwmon_of("/", str(sysfs), dev=(259, 2))
    assert h is not None and os.path.realpath(h) == os.path.realpath(str(hw))
    r = G.ssd_via_sysfs(h)
    assert r["composite"] == 45.85 and r["sensors"] == [52.85] and r["max"] == 52.85
    assert G.nvme_hwmon_of("/", str(sysfs), dev=(8, 1)) is None          # not an NVMe volume: no route


@pytest.mark.skipif(os.name == "nt", reason="the Windows probe reads the real drive")
def test_probe_off_windows_says_not_available_and_why(tmp_path):
    p = G.SsdProbe(str(tmp_path), sysfs=str(tmp_path / "no_sysfs"))
    assert not p.available and p.read() is None
    assert "not available on" in p.reason and G.os_label() in p.reason


def test_status_does_not_claim_a_clean_disk_log_where_it_cannot_read_one(monkeypatch, capsys):
    monkeypatch.setattr(G, "disk_error_check_available", lambda: False)
    monkeypatch.setattr(G, "disk_errors_since_boot", lambda: pytest.fail("must not be read"))
    monkeypatch.setattr(G, "SsdProbe", _NoSsd)
    monkeypatch.setattr(G, "read", lambda *a, **k: {})
    monkeypatch.setattr(G.shutil, "which", lambda name: None)
    assert G.main(["status"]) == 0
    out = capsys.readouterr().out
    assert "not checked on" in out and "nvidia-smi not found" in out


def test_power_fallback_pauses_above_the_callers_watts_and_is_off_by_default():
    p = G.PauseLogic()                                   # no max_watts: the draw never pauses
    assert p.update(50.0, 40.0, 79.0) is None
    p = G.PauseLogic(max_watts=30.0)
    assert p.update(50.0, 40.0, 30.0) is None            # at the limit: runs
    assert p.update(50.0, 40.0, None) is None            # no reading: never pauses
    assert p.update(50.0, 40.0, 36.0) == "pause" and "36 W" in p.reason
    assert p.update(50.0, 40.0, 31.0) is None            # still above the resume level
    assert p.update(50.0, 40.0, 8.0) == "resume"
    p = G.PauseLogic(max_watts=35.0, resume_watts=30.0)
    assert p.update(50.0, 40.0, 36.0) == "pause"
    assert p.update(50.0, 40.0, 33.0) is None
    assert p.update(85.0, 40.0, 10.0) is None            # cool on power, but the GPU is still hot
    assert p.update(55.0, 40.0, 10.0) == "resume"
