# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Test configuration.

A KRL post needs a KUKA controller generation (KR C2 or KR C4): the station stores the user's choice and lithocam does
not assume one (lithocam.controller, H5 2026-11-16). The tests that post KRL for a studio KUKA robot are not about the
choice, so by default every KUKA robot row states the default generation KR C4, as a robot row may
(controller_profiles.json default_generation). A test of the choice itself is marked `generation_unset`: the robots then
state nothing and the user must choose.
"""
import importlib.util
import os
import sys
import zlib

import pytest

# ---------------------------------------------------------------- the studio window tests' conditions
# The window tests measure sizes in pixels, so they state the conditions here instead of taking the machine's
# (measured 2026-11-23, docs/PLATFORMS.md): the offscreen plug-in on Windows reads fonts only from QT_QPA_FONTDIR and
# without it has no font at all (the studio window then asks for 2018 px); its screen is 800 x 800 at 96 dpi and
# scale 1 on Windows and Linux. Set before any test module makes the QApplication; a value the user set is kept.
os.environ.setdefault("QT_ENABLE_HIGHDPI_SCALING", "0")
os.environ.setdefault("QT_SCALE_FACTOR", "1")
os.environ.setdefault("QT_FONT_DPI", "96")
if sys.platform == "win32":
    os.environ.setdefault("QT_QPA_FONTDIR", os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts"))

# The independent post checker (lithocam.verify.checker): experimental and off by default (owner decision 2026-12-07);
# the tests run the release setting, and a test that needs the checker sets LITHOCAM_VERIFY=1 itself
# (test_verify_checker, test_checker_on_machine_posts).

STUDIO_FONT = ("Segoe UI", 9)          # the studio's font on Windows, which the window tests are written for
# Where Segoe UI is missing (Linux), its stand-in: Liberation Sans has the widths of Arial, 4 % wider than Segoe UI
# (163 and 170 px for the same text at 9 pt, measured on the Windows runner).
STUDIO_FONT_STAND_IN = "Liberation Sans"


@pytest.fixture(scope="session", autouse=True)
def _studio_qt_conditions():
    """When a collected test module imported PySide6: the QApplication is made here, before any module fixture, with
    the offscreen guard (Qt3D null renderer on Windows offscreen) and the application font STUDIO_FONT (or its stand-in
    where it is missing). The test modules take this QApplication (QApplication.instance())."""
    if "PySide6" not in sys.modules:
        yield
        return
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")          # as every studio test module sets it
    from PySide6.QtGui import QFont, QFontDatabase
    from PySide6.QtWidgets import QApplication
    try:
        from lithocam.studio.progress_ui import offscreen_guard
        offscreen_guard()
    except ImportError:
        pass
    app = QApplication.instance() or QApplication([])
    families = set(QFontDatabase.families())
    if STUDIO_FONT[0] not in families and STUDIO_FONT_STAND_IN in families:
        QFont.insertSubstitution(STUDIO_FONT[0], STUDIO_FONT_STAND_IN)
    app.setFont(QFont(*STUDIO_FONT))
    yield


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_teardown(item, nextitem):
    """After each test (and its fixtures' teardown): every studio window that was closed is destroyed. A test closes
    the windows it made but nothing deletes them, and a closed window keeps its Qt3D engine, which goes on rendering
    frames into its own OpenGL context. In WSL, Mesa's D3D12 driver on the Intel GPU driver corrupts the heap once a
    few such contexts live together: segmentation fault in malloc inside the Intel shader compiler (libigc), called
    from QOpenGLContext::makeCurrent in Qt3D's frame (test_studio_left.py, measured 2026-11-24; the same tests pass on
    Mesa llvmpipe). Only windows whose closeEvent ran are deleted: it stopped their worker threads (a QThread
    destroyed while running aborts the process)."""
    yield
    if "PySide6" not in sys.modules:
        return
    from PySide6.QtCore import QCoreApplication, QEvent
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance()
    if not isinstance(app, QApplication):       # none, or a QGuiApplication (a figure test made it): no widgets
        return
    closed = [w for w in app.topLevelWidgets() if hasattr(w, "close_report") and not w.isVisible()]
    for w in closed:
        w.deleteLater()
    if closed:
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)

# Optional packages of the extras in python/pyproject.toml. A test module that imports one at the top is skipped, with
# the reason, when that package is not installed (pytest -rs prints it). An installed package that fails to import
# stays an error.
OPTIONAL_PACKAGES = ("numpy", "manifold3d", "PySide6", "OCP", "tesseract_robotics", "warp", "quiddity", "ruckig")


def _absent_optional(exc):
    """The skip reason when exc is the import error of an absent optional package or of the absent core, else None.
    The core counts as absent only when LITHOCAM_CORE is unset: a core that LITHOCAM_CORE names but that does not
    load stays an error."""
    if isinstance(exc, ModuleNotFoundError) and exc.name:
        root = exc.name.split(".")[0]
        if root in OPTIONAL_PACKAGES and importlib.util.find_spec(root) is None:
            return "{} is not installed (optional extra; see python/pyproject.toml)".format(root)
    if isinstance(exc, ImportError) and str(exc).startswith("_lithocam not found") \
            and not os.environ.get("LITHOCAM_CORE"):
        return "_lithocam core not built and LITHOCAM_CORE not set (bindings/README.md)"
    return None


class _OptionalDepsModule(pytest.Module):
    """A test module whose import fails only because an optional package or the core is absent is skipped."""

    def collect(self):
        try:
            return super().collect()
        except self.CollectError as e:
            reason = _absent_optional(e.__cause__)
            if reason is None:
                raise
            pytest.skip("{}: {}".format(self.path.name, reason), allow_module_level=True)


@pytest.hookimpl(tryfirst=True)
def pytest_pycollect_makemodule(module_path, parent):
    if module_path.name == "__init__.py":
        return None
    return _OptionalDepsModule.from_parent(parent, path=module_path)


def pytest_configure(config):
    config.addinivalue_line("markers", "generation_unset: the KUKA robots state no default controller generation")
    config.addinivalue_line("markers", "slow: tier 2, run nightly; CI runs tier 1 with -m 'not slow'")
    config.addinivalue_line("markers", "cable_unset: a test of the real cable rules (they hold for every test unless it "
                                       "is marked cable_stub)")
    config.addinivalue_line("markers", "cable_stub: TEST SHORTCUT: a station without cable data counts as one whose "
                                       "dressing limits nothing, one without body clearance or turntable E1 data as "
                                       "one with them entered at the planner's values (tests/conftest.py); only for "
                                       "tests not about the cell data")


# Test files that took 40 to 230 s each in the WSL run of 2026-11-23 (about 10 of the 31 minutes of the with-core
# suite). They carry the `slow` marker: tier 2, nightly in CI.
SLOW_FILES = {"test_meshsim.py", "test_ruled.py", "test_ruledmesh.py", "test_wiresim.py", "test_statue_plan_cache.py"}


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(config, items):
    """LITHOCAM_TEST_SHARD=i/n (CI) keeps the test files whose name has CRC-32 % n == i and deselects the others, so
    n jobs with i = 0 .. n-1 run every test once. Unset (the default): every test runs. Files in SLOW_FILES get the
    `slow` marker first (this hook runs before the -m selection)."""
    for item in items:
        if item.path.name in SLOW_FILES:
            item.add_marker(pytest.mark.slow)
    shard = os.environ.get("LITHOCAM_TEST_SHARD", "").strip()
    if not shard:
        return
    i, n = (int(v) for v in shard.split("/"))
    keep, drop = [], []
    for item in items:
        (keep if zlib.crc32(item.path.name.encode()) % n == i else drop).append(item)
    if drop:
        config.hook.pytest_deselected(items=drop)
        items[:] = keep


@pytest.fixture(autouse=True)
def _stock_on_the_cpu(request, monkeypatch):
    """The stock simulations use the GPU by default where one is present (lithocam.gpu.stock). Tests must not depend
    on a GPU: every test runs the CPU stock (LITHOCAM_GPU_STOCK=0) except the GPU test modules (test_gpu_*), which
    set the switch themselves and run under tools/gpu_guard.py."""
    if not request.node.module.__name__.split(".")[-1].startswith("test_gpu_"):
        monkeypatch.setenv("LITHOCAM_GPU_STOCK", "0")


@pytest.fixture(autouse=True)
def _no_plan_files(request, monkeypatch):
    """The statue steps keep pass plans as files shared between processes (studio.statue_ops, LITHOCAM_PLAN_CACHE).
    Tests must not read a plan an earlier test or run stored: the files are off except in the test module of the
    files themselves, which sets its own folder."""
    if request.node.module.__name__.split(".")[-1] != "test_statue_plan_cache":
        monkeypatch.setenv("LITHOCAM_PLAN_CACHE", "0")


@pytest.fixture(autouse=True)
def _no_progress_history(request, monkeypatch):
    """The progress panel stores how long steps took in a file in the user's folder (studio.progress_events,
    LITHOCAM_PROGRESS_HISTORY). Tests must not read or write it: off, except where a test names its own file."""
    monkeypatch.setenv("LITHOCAM_PROGRESS_HISTORY", "0")


@pytest.fixture(autouse=True)
def _kuka_default_generation(request, monkeypatch):
    try:
        from lithocam import controller
    except ImportError:             # lithocam not importable: nothing to configure
        return
    if request.node.get_closest_marker("generation_unset"):
        return
    for row in controller.table()["robots"].values():
        if row.get("generations"):
            monkeypatch.setitem(row, "default_generation", "KR C4")


# A post needs the cell's cable allowance (studio.cell_limits, owner's ruling 2026-11-24): without cable data a program
# is planned with a simulation placeholder on the wrist and refused at the Post gate. Every test runs on the real
# rules. A test that plans and posts a station without cable data and is not about the allowance opts in to the test
# shortcut with the marker `cable_stub` (on the test, or `pytestmark` on its module): a station without cable data
# then counts as one whose dressing does not limit the wrist or the table (nothing limited, postable), and the
# planner (and its worker processes, through LITHOCAM_CABLE_PLACEHOLDER=0) plans without the placeholder. The marked
# tests are listed by `pytest --markers` and `pytest -m cable_stub --collect-only`. The same shortcut covers the other
# required cell data of the Post gate (owner 2026-12-05): a station without body clearance counts as one entered at
# the planner's 0 mm, a turntable driven as E1 without its travel, speed or step as one entered at the planner's
# values (studio.program.cell_data_missing reports nothing for them); the plans are the same.
TEST_CABLE_HOW = "TEST: a test marked cable_stub (tests/conftest.py)"


def _entered_stub(real):
    def entered(value, has_table=True):
        if value not in (None, False, {}):
            return real(value, has_table)
        from lithocam.studio import cell_limits
        out = {k: {"deg": None, "source": "not limited", "how": TEST_CABLE_HOW} for k in cell_limits.CABLE_AXES}
        out.update(flags=[], postable=True, neutral4_deg=0.0, neutral6_deg=0.0, table_neutral_deg=0.0,
                   wrist_rule=None, wrist={"source": "not limited", "how": TEST_CABLE_HOW})
        return out
    return entered


def _stub_on(mp):
    try:
        from lithocam.studio import cell_limits, program
    except ImportError:
        return
    mp.setenv("LITHOCAM_CABLE_PLACEHOLDER", "0")
    mp.setattr(cell_limits, "cable_settings", _entered_stub(cell_limits.cable_settings))
    real_missing = cell_limits.clearance_missing
    mp.setattr(cell_limits, "clearance_missing", lambda value: [] if value in (None, {}, False) else
               real_missing(value))
    real_e1 = program.table_e1_missing

    def e1_missing(station):        # like the two above: any E1 value entered, the real rule runs (audit 2026-12-05)
        tt = getattr(station, "turntable", None) or {}
        return real_e1(station) if any(tt.get(k) is not None for k in program.TABLE_E1_DEFAULTS) else []
    mp.setattr(program, "table_e1_missing", e1_missing)


@pytest.fixture(scope="module", autouse=True)
def _cable_stub_module(request):
    """A module marked `cable_stub` (pytestmark): the shortcut for the whole module, its module fixtures included."""
    if not any(m.name == "cable_stub" for m in request.node.iter_markers()):
        yield
        return
    mp = pytest.MonkeyPatch()
    _stub_on(mp)
    yield
    mp.undo()


@pytest.fixture(autouse=True)
def _cable_stub_test(request, monkeypatch):
    """A test marked `cable_stub` (and not its whole module): the shortcut for that test."""
    if request.node.get_closest_marker("cable_stub") is None:
        return
    if any(m.name == "cable_stub" for m in request.node.parent.iter_markers()):
        return                                       # the module fixture holds it
    _stub_on(monkeypatch)
