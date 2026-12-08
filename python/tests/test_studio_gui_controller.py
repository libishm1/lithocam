# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Studio window, offscreen: the controller limits group on the Station page (H1, 2026-11-16): the state badge, the
locked fields, the confirmation of Edit controller limits, the banner after an edit, Restore suggested, the dry run and
the post prompts."""
import os

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
try:
    from lithocam.studio.core import lc  # noqa: F401
except ImportError:
    pytest.skip("_lithocam not built (bindings/); set LITHOCAM_CORE", allow_module_level=True)

from PySide6.QtWidgets import QApplication, QGroupBox, QLabel, QLineEdit, QPushButton, QSpinBox  # noqa: E402

from lithocam import controller  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def _studio(A, robot="kr120"):
    from lithocam.studio import api
    w = A.Studio()
    w.station = api.Session(robot).station
    w.props.show_station(w.station, w._station_edited, w)
    return w


def _g(w, cls, name):
    return w.props.findChild(cls, name)


def _asked(w, monkeypatch, answers):
    """Replace the confirmation with answers by dialog title (default: No); returns the list of titles asked."""
    seen = []

    def confirm(title, text):
        seen.append(title)
        return answers.get(title, False)
    monkeypatch.setattr(w, "_confirm", confirm)
    return seen


def test_group_shows_a_badge_with_the_suggested_state_and_locked_fields(qapp):
    from lithocam.studio import app as A
    w = _studio(A)
    try:
        assert _g(w, QGroupBox, "controller_group").title().startswith("Advanced")
        badge = _g(w, QLabel, "controller_badge").text()
        assert "suggested" in badge and "not verified on a controller" in badge
        assert _g(w, QLabel, "controller_banner").isHidden()
        ml = _g(w, QSpinBox, "ctl_max_lines")
        assert ml.value() == 1400 and not ml.isEnabled()
        assert not _g(w, QSpinBox, "ctl_max_bytes").isEnabled() and not _g(w, QLineEdit, "ctl_naming").isEnabled()
        assert _g(w, QPushButton, "ctl_btn_edit").isEnabled()
        assert not _g(w, QPushButton, "ctl_btn_record").isEnabled()          # nothing to record yet
    finally:
        w.close()


def test_edit_needs_a_confirmation_then_unlocks_and_the_banner_asks_for_a_dry_run(qapp, monkeypatch):
    from lithocam.studio import app as A
    w = _studio(A)
    try:
        seen = _asked(w, monkeypatch, {})
        _g(w, QPushButton, "ctl_btn_edit").click()
        assert seen == ["Edit controller limits"] and not _g(w, QSpinBox, "ctl_max_lines").isEnabled()
        w._controller_apply("max_lines", 800)                                  # still locked: refused
        assert w.station.controller is None and "locked" in w.log.toPlainText()
        _asked(w, monkeypatch, {"Edit controller limits": True})
        _g(w, QPushButton, "ctl_btn_edit").click()
        ml = _g(w, QSpinBox, "ctl_max_lines")
        assert ml.isEnabled()
        ml.setValue(800)
        ml.editingFinished.emit()
        p = w.station.controller
        assert p["state"] == "edited" and p["max_lines"] == 800 and p["history"][-1]["old"] == 1400
        assert "edited" in _g(w, QLabel, "controller_badge").text()
        banner = _g(w, QLabel, "controller_banner")
        assert not banner.isHidden() and "dry run before production" in banner.text().lower()
    finally:
        w.close()


def test_restore_suggested_returns_the_default_and_locks_again(qapp, monkeypatch):
    from lithocam.studio import app as A
    w = _studio(A)
    try:
        _asked(w, monkeypatch, {"Edit controller limits": True})
        _g(w, QPushButton, "ctl_btn_edit").click()
        w._controller_apply("max_lines", 800)
        _g(w, QPushButton, "ctl_btn_restore").click()
        ml = _g(w, QSpinBox, "ctl_max_lines")
        assert ml.value() == 1400 and not ml.isEnabled()
        assert "suggested" in _g(w, QLabel, "controller_badge").text()
        assert _g(w, QLabel, "controller_banner").isHidden()
    finally:
        w.close()


def test_dry_run_button_builds_saves_and_a_recorded_pass_sets_the_badge(qapp, monkeypatch, tmp_path):
    from lithocam.studio import app as A
    w = _studio(A)
    try:
        _asked(w, monkeypatch, {"Edit controller limits": True})
        _g(w, QPushButton, "ctl_btn_edit").click()
        w._controller_apply("max_lines", 200)
        monkeypatch.setattr(A.QFileDialog, "getExistingDirectory", lambda *a, **k: str(tmp_path))
        _g(w, QPushButton, "ctl_btn_dry").click()
        # one program folder <chosen>/<package name>/ (owner decision 2026-12-06), nothing loose beside it
        top = sorted(f.name for f in tmp_path.iterdir())
        assert len(top) == 1 and top[0].startswith("DRY_RUN")
        names = sorted(f.name for f in (tmp_path / top[0]).iterdir())
        assert len(names) >= 4 and all("DRY_RUN" in n for n in names)
        assert "Posted: {} pages + wrapper".format(len(names) - 1) in w.log.toPlainText()
        assert _g(w, QPushButton, "ctl_btn_record").isEnabled()
        assert "Cartesian targets: PASS" in w.log.toPlainText()
        assert w._controller_record("refused", "OfficeLite", 2)               # a refusal is recorded, not a pass
        assert "edited" in _g(w, QLabel, "controller_badge").text()
        assert w._controller_record("loaded and ran", "KUKA OfficeLite")
        badge = _g(w, QLabel, "controller_badge").text()
        assert "dry-run passed" in badge and "KUKA OfficeLite" in badge
        assert _g(w, QLabel, "controller_banner").isHidden()
        assert not _g(w, QSpinBox, "ctl_max_lines").isEnabled()                # locked again after the record
    finally:
        w.close()


def test_export_import_buttons_keep_the_state(qapp, monkeypatch, tmp_path):
    from lithocam.studio import app as A
    w = _studio(A)
    try:
        _asked(w, monkeypatch, {"Edit controller limits": True, "Import controller profile": True})
        _g(w, QPushButton, "ctl_btn_edit").click()
        w._controller_apply("max_lines", 300)
        f = tmp_path / "shop.json"
        w._controller_export(str(f))
        w2 = _studio(A)
        try:
            _asked(w2, monkeypatch, {"Import controller profile": True})
            w2._controller_import(str(f))
            assert w2.station.controller["max_lines"] == 300 and w2.station.controller["state"] == "edited"
        finally:
            w2.close()
    finally:
        w.close()


def _plan_studio(A, tmp_path, monkeypatch, robot="kr120"):
    from lithocam.studio import api, program
    from test_post_gate import _dome_session
    s = _dome_session(tmp_path, robot)
    r = s.simulate("Main")
    w = A.Studio()
    w._set_robot(robot)                       # the cell's own dialects in the post box
    w.station = s.station
    w.expansion, w._expanded_prog = r.expansion, s.station.programs[0]
    w.post_box.setCurrentIndex(max(0, w.post_box.findData(program.ROBOTS[robot][2])))
    # Post writes its file here ("Posted" is set only after the file is written)
    monkeypatch.setattr(A.QFileDialog, "getSaveFileName", lambda *a, **k: (str(tmp_path / "posted.out"), ""))
    return w


def test_post_asks_before_posting_with_edited_limits_and_no_dry_run(qapp, monkeypatch, tmp_path):
    from lithocam.studio import app as A
    w = _plan_studio(A, tmp_path, monkeypatch)
    try:
        w.station.controller = controller.change(controller.of_station(w.station), {"max_lines": 600},
                                                 allow_change_limits=True)
        seen = _asked(w, monkeypatch, {"No collision check": True})
        w._post()
        assert "Controller limits not verified" in seen and w._posted_key is None
        assert "dry run is recorded" in w.log.toPlainText()
        _asked(w, monkeypatch, {"No collision check": True, "Controller limits not verified": True})
        w._post()
        assert w._posted_key == w.expansion.key
        assert "controller limits edited on" in w.output.toPlainText()
    finally:
        w.close()


def test_post_asks_before_a_placeholder_centre_of_gravity(qapp, monkeypatch, tmp_path):
    from lithocam.studio import app as A, program
    w = _plan_studio(A, tmp_path, monkeypatch)
    try:
        monkeypatch.setattr(program, "placeholder_cog_tools", lambda recs: ["W7"])
        seen = _asked(w, monkeypatch, {"No collision check": True})
        w._post()
        assert "Centre of gravity is a placeholder" in seen
        _asked(w, monkeypatch, {"No collision check": True, "Centre of gravity is a placeholder": True})
        w._post()
        assert w._posted_key == w.expansion.key
    finally:
        w.close()


def test_urscript_robot_group_is_inactive(qapp):
    from lithocam.studio import app as A
    w = _studio(A, "ur10e")
    try:
        assert not _g(w, QPushButton, "ctl_btn_edit").isEnabled() and not _g(w, QPushButton, "ctl_btn_dry").isEnabled()
        assert "not used" in _g(w, QLabel, "ctl_why").text()
    finally:
        w.close()


# ---------------------------------------------------------------- KUKA controller generation selector (H5, 2026-11-16)
@pytest.mark.generation_unset
def test_the_selector_forces_a_choice_loads_the_suggestion_and_records_the_switch(qapp, monkeypatch):
    from PySide6.QtWidgets import QComboBox
    from lithocam.studio import app as A
    w = _studio(A)
    try:
        box = _g(w, QComboBox, "ctl_generation")
        assert [box.itemText(i) for i in range(box.count())] == ["Not chosen", "KR C4", "KR C2", "KR C5"]
        assert box.currentData() is None and controller.generation_missing(controller.of_station(w.station))
        why = _g(w, QLabel, "ctl_gen_why").text()
        assert "generation is not stated for robot kr120" in why and "does not assume one" in why
        assert "not chosen" in _g(w, QLabel, "controller_badge").text()
        assert _g(w, QSpinBox, "ctl_max_lines").value() == 0                      # no suggestion before the choice
        box.setCurrentIndex(box.findData("KR C2"))
        p = controller.of_station(w.station)
        assert p["generation"] == "KR C2" and _g(w, QSpinBox, "ctl_max_lines").value() == 2500
        assert p["history"][-1]["kind"] == "generation" and "chosen by the user" in _g(w, QLabel, "ctl_gen_why").text()
        posts = [w.post_box.itemData(i) for i in range(w.post_box.count())]
        assert "kuka_krc2" in posts and "kuka_krc4" not in posts                 # the post list follows the generation
        # an edited profile asks before a switch; No keeps it
        seen = _asked(w, monkeypatch, {"Edit controller limits": True})
        _g(w, QPushButton, "ctl_btn_edit").click()
        w._controller_apply("max_lines", 900)
        assert controller.of_station(w.station)["state"] == "edited"
        box.setCurrentIndex(box.findData("KR C4"))
        assert seen[-1] == "Switch controller generation" and controller.of_station(w.station)["generation"] == "KR C2"
        assert box.currentData() == "KR C2"                                        # the box shows the kept generation
        _asked(w, monkeypatch, {"Switch controller generation": True})
        box.setCurrentIndex(box.findData("KR C4"))
        p = controller.of_station(w.station)
        assert (p["generation"], p["state"], p["max_lines"]) == ("KR C4", "suggested", 1400)
        assert "kuka_krc4" in [w.post_box.itemData(i) for i in range(w.post_box.count())]
    finally:
        w.close()


def test_the_selector_is_absent_for_robots_without_generations(qapp):
    from PySide6.QtWidgets import QComboBox
    from lithocam.studio import app as A
    for robot in ("irb6700", "ur10e"):
        w = _studio(A, robot)
        try:
            assert _g(w, QComboBox, "ctl_generation") is None
        finally:
            w.close()
