# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""lithocam.gpu.devices: choice, refusal, CPU fallbacks, chunk size, report. All but the last two tests run on a fake
device list (no GPU, no Warp). The last two need a CUDA device and skip without one."""
import numpy as np
import pytest

from lithocam import gpu
from lithocam.gpu import devices as D

GIB = 2 ** 30
ARCHS = [75, 80, 86, 89, 90]


def dev(o, name, arch=86, sm=40, total=8, free=None, uuid=None):
    return D.Dev(ordinal=o, name=name, arch=arch, sm_count=sm, total_memory=int(total * GIB),
                 free_memory=int((total if free is None else free) * GIB), pci_bus_id="0000:0%d:00" % o,
                 uuid=uuid or "GPU-0000000%d-aaaa" % o, mempool=True)


def snap(*devs, driver=(13, 3), toolkit=(13, 4), archs=ARCHS, error=""):
    return D.Snapshot(list(devs), driver, toolkit, list(archs), error)


TWO = snap(dev(0, "Small Card", total=6, sm=30), dev(1, "Big Card", total=24, sm=80))


def test_choice_takes_the_most_memory_then_sms_then_lowest_ordinal():
    c = D.choose(TWO, {})
    assert c.device.ordinal == 1 and not c.refused and "most memory" in c.reason
    tie = snap(dev(0, "A", total=8, sm=20), dev(1, "B", total=8, sm=40), dev(2, "C", total=8, sm=40))
    assert D.choose(tie, {}).device.ordinal == 1
    same = snap(dev(0, "A"), dev(1, "A"))
    assert D.choose(same, {}).device.ordinal == 0
    assert D.alias(D.choose(TWO, {}).device) == "cuda:1"


def test_env_override_by_ordinal_name_and_uuid():
    assert D.choose(TWO, {D.ENV_DEVICE: "0"}).device.name == "Small Card"
    assert D.choose(TWO, {D.ENV_DEVICE: "small"}).device.ordinal == 0
    assert D.choose(TWO, {D.ENV_DEVICE: "GPU-00000001-AAAA"}).device.ordinal == 1
    c = D.choose(TWO, {D.ENV_DEVICE: "1"})
    assert D.ENV_DEVICE in c.reason


def test_unknown_override_is_a_clear_error_and_a_cpu_refusal_through_chosen():
    with pytest.raises(D.DeviceError) as ex:
        D.choose(TWO, {D.ENV_DEVICE: "7"})
    assert "LITHOCAM_GPU_DEVICE" in str(ex.value) and "Big Card" in str(ex.value)
    with pytest.raises(D.DeviceError):
        D.choose(TWO, {D.ENV_DEVICE: "nonesuch"})
    c = D.chosen(TWO, {D.ENV_DEVICE: "nonesuch"})
    assert c.device is None and "matches no CUDA device" in c.refused


def test_a_device_with_too_little_memory_is_refused_with_the_reason():
    s = snap(dev(0, "Tiny", total=2))
    c = D.choose(s, {})
    assert c.device is not None and "2 GiB" in c.refused and "minimum is 4 GiB" in c.refused
    assert D.check(c.device, s, {D.ENV_MIN_GIB: "1"}) == ""             # the minimum is a setting
    assert D.check(dev(0, "Four", total=4), snap(), {}) == ""           # exactly the minimum is accepted


def test_an_unsupported_architecture_is_refused():
    s = snap(dev(0, "Old", arch=52))
    r = D.choose(s, {}).refused
    assert "sm_52" in r and "does not support" in r


def test_a_driver_older_than_the_toolkit_is_refused_a_newer_minor_is_not():
    d = dev(0, "Card")
    assert "older than the CUDA toolkit" in D.check(d, snap(d, driver=(11, 8), toolkit=(12, 4)), {})
    assert D.check(d, snap(d, driver=(13, 3), toolkit=(13, 4)), {}) == ""   # this PC: minor compatibility
    assert D.check(d, snap(d, driver=None, toolkit=None), {}) == ""         # unknown versions do not refuse


def test_versions_from_ints_and_tuples():
    assert D._ver(12080) == (12, 8) and D._ver((13, 3)) == (13, 3) and D._ver(None) is None


def test_no_cuda_device_and_no_warp_give_the_cpu_path_with_a_reason():
    c = D.choose(snap(error="warp unavailable: No module named 'warp'"), {})
    assert c.device is None and "warp unavailable" in c.refused
    assert D.status_line(snap(error="warp has no CUDA device"), {}) == "GPU: none (CPU path: warp has no CUDA device)"
    assert "none" in D.report(snap(error="warp has no CUDA device"), {})


def test_the_package_reports_a_refused_device_through_why_not(monkeypatch):
    monkeypatch.delenv("LITHOCAM_FORCE_CPU", raising=False)
    monkeypatch.delenv(D.ENV_DEVICE, raising=False)
    monkeypatch.setattr(D, "_snap", snap(dev(0, "Tiny", total=2)))
    monkeypatch.setattr(gpu, "_wp", None)
    monkeypatch.setattr(gpu, "_wp_error", None)
    monkeypatch.setattr(gpu, "_device", None)
    assert gpu.warp() is None and not gpu.available()
    assert "minimum is 4 GiB" in gpu.why_not()


def test_the_package_picks_the_chosen_device_for_DEVICE(monkeypatch):
    pytest.importorskip("warp")
    monkeypatch.delenv("LITHOCAM_FORCE_CPU", raising=False)
    monkeypatch.delenv(D.ENV_DEVICE, raising=False)
    monkeypatch.setattr(D, "_snap", snap(dev(0, "Small Card", total=6), dev(1, "Big Card", total=24)))
    monkeypatch.setattr(gpu, "_wp", None)
    monkeypatch.setattr(gpu, "_wp_error", None)
    monkeypatch.setattr(gpu, "_device", None)
    assert gpu.warp() is not None and gpu.DEVICE == "cuda:1"


def test_importing_the_gpu_modules_opens_no_warp_in_a_fresh_process():
    """Every GPU module asks gpu.device() at use time: importing one never imports Warp nor opens a CUDA context
    (gpu._wp stays None). gpu/swept.py once did `from . import DEVICE`, which ran gpu.warp() at import and froze the
    device. A fresh interpreter, so no earlier test has already opened Warp."""
    import os
    import subprocess
    import sys
    mods = ["swept", "clear", "convexdist", "kinematics", "lscm", "meshdist", "sdf", "zmap"]
    code = ("import importlib, sys\n"
            "from lithocam import gpu\n"
            "for m in {!r}:\n"
            "    importlib.import_module('lithocam.gpu.' + m)\n"
            "    assert gpu._wp is None and gpu._device is None, m\n"
            "    assert 'warp' not in sys.modules, m\n"
            "print('NO_WARP_OK')\n").format(mods)
    src = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
    env = dict(os.environ, PYTHONPATH=src + os.pathsep + os.environ.get("PYTHONPATH", ""))
    env.pop("LITHOCAM_FORCE_CPU", None)
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300, env=env)
    assert r.returncode == 0 and "NO_WARP_OK" in r.stdout, r.stderr[-2000:]


def test_a_failed_probe_gives_the_cpu_path_line_and_never_raises():
    """The real probe (no fake): a child that cannot answer in time gives the CPU-path dict, it does not raise."""
    r = D.probe(timeout=0.001)
    assert set(r) == {"status", "report", "info"}
    assert r["status"].startswith("GPU: none (CPU path: TimeoutExpired") and "probe failed" in r["report"]
    assert "TimeoutExpired" in r["info"]["error"]


def test_force_cpu_wins(monkeypatch):
    monkeypatch.setenv("LITHOCAM_FORCE_CPU", "1")
    assert gpu.forced_cpu() and not gpu.available() and "LITHOCAM_FORCE_CPU" in gpu.why_not()


def test_status_line_and_report_name_the_chosen_device():
    assert D.status_line(TWO, {}) == "GPU: Big Card (sm_86, 24 GiB)"
    assert D.status_line(snap(dev(0, "Quadro RTX 4000", arch=75)), {}) == "GPU: Quadro RTX 4000 (sm_75, 8 GiB)"
    assert D.status_line(snap(dev(0, "Tiny", total=2)), {}).startswith("GPU: none (CPU path: Tiny has 2 GiB")
    r = D.report(TWO, {})
    assert "cuda:0" in r and "cuda:1" in r and "chosen: cuda:1" in r and "driver CUDA 13.3" in r
    i = D.info(TWO, {})
    assert len(i["devices"]) == 2 and i["chosen"]["name"] == "Big Card" and i["toolkit"] == "13.4"


def test_chunk_rows_from_free_memory():
    assert D.chunk_rows(8 * GIB, 4800) == 65536                       # the cap
    assert D.chunk_rows(8 * GIB, 4800, cap=4096) == 4096
    assert D.chunk_rows(1 * GIB, 4800, share=0.25, cap=10 ** 9) == (int(GIB * 0.25) // 4800 // 64) * 64
    assert D.chunk_rows(1000, 4800) == D.DEFAULT_CHUNK                # never under today's 512
    assert D.chunk_rows(0, 4800) == 512 and D.chunk_rows(GIB, 0) == 512
    assert D.chunk_rows(8 * GIB, 4800, cap=4096) % 64 == 0


def test_the_default_chunk_stays_512_and_auto_is_opt_in():
    assert D.chunk_setting(GIB, 4800, {}) == 512
    assert D.chunk_setting(GIB, 4800, {D.ENV_CHUNK: "auto"}) == D.chunk_rows(GIB, 4800)
    assert D.chunk_setting(GIB, 4800, {D.ENV_CHUNK: "2048"}) == 2048
    assert D.chunk_setting(GIB, 4800, {D.ENV_CHUNK: "junk"}) == 512
    from lithocam.gpu import convexdist as CD
    assert CD.CHUNK == 512


def _problem(seed=3):
    from lithocam.gpu import convexdist as CD
    rng = np.random.default_rng(seed)

    def rot():
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        w, x, y, z = q
        return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                         [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                         [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    nw, nb = 2, 4
    bodies = [CD.mesh_shape(rng.normal(size=(rng.integers(4, 30), 3)) * 0.05)[0] for _ in range(nb)]
    world = [[CD.vertex_piece(rng.normal(size=(rng.integers(4, 12), 3)) * 0.03 + rng.uniform(-0.3, 0.3, 3))
              for _ in range(5)] for _ in range(nw)]
    thr = rng.uniform(0.0, 0.03, (nw, nb))
    P = CD.ClearProblem(bodies, world, thr)
    n = 1300
    R = np.array([[[rot() for _ in range(nb)] for _ in range(nw)] for _ in range(n)])
    t = rng.uniform(-0.5, 0.5, (n, nw, nb, 3))
    return P, R, t


def test_gpu_verdicts_do_not_depend_on_the_chunk_size():
    if not gpu.available():
        pytest.skip("no Warp / CUDA device (or LITHOCAM_FORCE_CPU)")
    P, R, t = _problem()
    free = int(gpu.warp().get_device(gpu.DEVICE).free_memory)
    auto = D.chunk_rows(free, P.nw * P.nb * 48, cap=4096)
    sizes = sorted({512, 4096, auto})
    outs = [P.verdicts(R, t, chunk=c) for c in sizes]
    for c, (nc, ct) in zip(sizes, outs):
        assert np.array_equal(nc, outs[0][0]) and np.array_equal(ct, outs[0][1]), "chunk {}".format(c)
    assert 0 < np.count_nonzero(~outs[0][0]) < len(R)             # both outcomes occur: the test can fail
    assert P.stats["overflow_samples"] == 0


def test_gpu_chunk_auto_through_the_default_argument_gives_the_same_verdicts(monkeypatch):
    """LITHOCAM_GPU_CHUNK=auto with the default chunk argument (the path a planner takes, convexdist._chunk): the rows
    come from the free memory (chunk_rows is asked) and the verdicts equal the fixed 512 chunk."""
    if not gpu.available():
        pytest.skip("no Warp / CUDA device (or LITHOCAM_FORCE_CPU)")
    P, R, t = _problem()
    ref = P.verdicts(R, t, chunk=512)
    asked = []
    real = D.chunk_rows
    monkeypatch.setattr(D, "chunk_rows", lambda *a, **k: asked.append(a) or real(*a, **k))
    monkeypatch.setenv(D.ENV_CHUNK, "auto")
    got = P.verdicts(R, t)
    assert asked and asked[0][0] > 0                               # the auto branch ran, from the free memory
    assert np.array_equal(got[0], ref[0]) and np.array_equal(got[1], ref[1])


def test_on_this_pc_the_cuda_device_is_found_chosen_and_reported():
    pytest.importorskip("warp")
    s = D.snapshot(refresh=True)
    if not s.devices:
        pytest.skip("no CUDA device")
    c = D.choose(s, {})
    assert c.device is not None and c.device.total_memory > 0 and c.device.arch in s.archs
    assert c.device.name in D.report(s, {}) and c.device.name in D.info(s, {})["chosen"]["name"]


def test_studio_status_bar_shows_the_gpu_line_and_about_has_the_report(monkeypatch):
    """The GPU line is asked after the window shows (never at construction) and a probe failure only changes the
    text. Fake answer: no GPU needed."""
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    try:
        from lithocam.studio import app as A
    except ImportError:
        pytest.skip("studio needs the core (LITHOCAM_CORE)")
    from PySide6.QtWidgets import QApplication, QMessageBox
    A.offscreen_guard()
    QApplication.instance() or QApplication([])
    monkeypatch.setattr(D, "probe", lambda timeout=120.0: {"status": "GPU: Fake Card (sm_80, 16 GiB)",
                                                           "report": "GPU\n  cuda:0  Fake Card", "info": {}})
    w = A.Studio()
    try:
        assert w.gpu_label.text() == "GPU: checking ..."               # nothing blocks the start
        w._gpu_known(D.probe())
        assert w.gpu_label.text() == "GPU: Fake Card (sm_80, 16 GiB)"
        shown = []
        monkeypatch.setattr(QMessageBox, "about", staticmethod(lambda parent, title, text: shown.append(text)))
        w._about()
        assert "Fake Card" in shown[0] and "lithocam" in shown[0]
    finally:
        w.close()
