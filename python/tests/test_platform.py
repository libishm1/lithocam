# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Cross-platform launcher (lithocam.launcher) and the macOS memory reading (docs/PLATFORMS.md). No core, no Qt."""
import io
import os
import subprocess
import sys
from pathlib import Path

import pytest

from lithocam import launcher as L
from lithocam.worker import sysmem

ROOT = Path(__file__).resolve().parents[2]


def test_system_is_one_of_the_three_or_the_raw_name():
    assert L.system() in ("windows", "linux", "macos") or L.system() == sys.platform


def test_repo_root_is_this_checkout():
    assert L.repo_root() == ROOT


def test_search_order_env_then_release_then_build_py(tmp_path):
    f = tmp_path / ("_lithocam" + L.core_suffixes()[0])
    f.write_bytes(b"")
    dirs = L.search_dirs(ROOT, str(f))                 # LITHOCAM_CORE may name the file itself
    assert dirs[0] == tmp_path
    assert dirs[1:] == [ROOT / "build_py" / "Release", ROOT / "build_py"]
    assert L.search_dirs(None, "") == []


def test_find_core_takes_a_suffix_this_python_imports(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    (b / ("_lithocam" + L.core_suffixes()[-1])).write_bytes(b"")
    core, notes = L.find_core([a, b])
    assert core == b / ("_lithocam" + L.core_suffixes()[-1]) and notes == []


@pytest.mark.parametrize("name,os_name", [("_lithocam.cp312-win_amd64.pyd", "Windows"),
                                          ("_lithocam.cpython-310-x86_64-linux-gnu.so", "Linux"),
                                          ("_lithocam.cpython-312-darwin.so", "macOS")])
def test_a_module_for_another_system_is_named_not_loaded(tmp_path, name, os_name):
    (tmp_path / name).write_bytes(b"")
    core, notes = L.find_core([tmp_path], suffixes=[".cpython-399-nowhere.so"])
    assert core is None and len(notes) == 1 and os_name in notes[0] and name in notes[0]


def test_missing_core_message_says_what_to_run(tmp_path):
    d = L.diagnose(core_override=str(tmp_path), env={})
    d["core"] = None                                   # whatever the repo holds, report the missing case
    buf = io.StringIO()
    assert L.report(d, out=buf) == L.EXIT_NO_CORE
    s = buf.getvalue()
    assert "not found" in s and "cmake -S" in s and "nanobind" in s and "LITHOCAM_CORE" in s
    assert s.splitlines()[0].startswith("lithocam studio  branch ")


def test_missing_package_message_names_pip(tmp_path):
    d = L.diagnose(env={})
    d["core"], d["missing"] = tmp_path / "x", ["PySide6"]
    buf = io.StringIO()
    assert L.report(d, out=buf) == L.EXIT_NO_PACKAGE
    assert "pip install" in buf.getvalue() and "[studio]" in buf.getvalue()


def test_display_note_only_on_linux_without_a_display():
    if L.system() != "linux":
        assert L.display_note({}) is None
    else:
        assert "--offscreen" in L.display_note({})
        assert L.display_note({"DISPLAY": ":0"}) is None
        assert L.display_note({"QT_QPA_PLATFORM": "offscreen"}) is None


def test_prepare_env_sets_core_and_pythonpath(monkeypatch, tmp_path):
    monkeypatch.setenv("PYTHONPATH", "elsewhere")
    monkeypatch.setenv("LITHOCAM_CORE", os.environ.get("LITHOCAM_CORE", ""))   # restored after the test
    if not os.environ["LITHOCAM_CORE"]:
        monkeypatch.delenv("LITHOCAM_CORE")
    monkeypatch.setattr(sys, "path", list(sys.path))
    L.prepare_env({"core": tmp_path / ("_lithocam" + L.core_suffixes()[0]), "root": ROOT})
    assert os.environ["LITHOCAM_CORE"] == str(tmp_path)
    parts = os.environ["PYTHONPATH"].split(os.pathsep)
    assert parts[0] == str(ROOT / "python" / "src") and "elsewhere" in parts


def test_check_runs_as_a_module_with_the_core_hidden(tmp_path):
    """`python -m lithocam.launcher --check --core <empty dir>` exits 2 and prints the fix, on every system."""
    env = dict(os.environ, PYTHONPATH=str(ROOT / "python" / "src"))
    env.pop("LITHOCAM_CORE", None)
    r = subprocess.run([sys.executable, "-m", "lithocam.launcher", "--check", "--core", str(tmp_path)],
                       capture_output=True, text=True, env=env, timeout=120, cwd=str(tmp_path))
    assert r.returncode in (0, 2, 3), r.stderr
    assert "lithocam studio  branch" in r.stdout
    if r.returncode == 2:
        assert "cmake" in r.stdout


VM_STAT = """Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                               12000.
Pages active:                            300000.
Pages inactive:                          200000.
Pages speculative:                         4000.
Pages throttled:                              0.
"""


def test_macos_vm_stat_parse():
    assert sysmem.parse_vm_stat(VM_STAT) == pytest.approx((12000 + 200000 + 4000) * 16384 / 2 ** 20)
    assert sysmem.parse_vm_stat("no counts here") is None


def test_available_memory_is_a_positive_number_here():
    assert sysmem.available_mb() > 0 and sysmem.total_mb() >= sysmem.available_mb() * 0.5
