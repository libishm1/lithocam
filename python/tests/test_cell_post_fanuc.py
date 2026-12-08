"""FANUC frame numbers on the Cell setup page (Station.cell_post fanuc_uframe / fanuc_utool): a Studio FANUC post
had no field for them and always refused (fanuc-native integration item)."""
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from lithocam import post, post_fanuc  # noqa: E402
from lithocam.studio import cell_setup as CS  # noqa: E402
from lithocam.studio import program  # noqa: E402


def _opts_of_write(monkeypatch, st, dialect):
    got = {}

    def write_files(recs, d, **opts):
        got.update(opts)
        raise ValueError("TEST stop")
    monkeypatch.setattr(post, "write_files", write_files)
    recs = [post.Rec("start", {"name": "Program1"}), post.Rec("movej", {"q": [0.0, -1.5708, 1.5708, -1.5708, -1.5708, 0.0]}),
            post.Rec("end")]
    with pytest.raises(program.PostRefused, match="TEST stop"):
        program.write_checked(st, program.load_robot("ur10e"), recs, dialect, production=False)
    return got


def test_the_frames_reach_the_fanuc_writer_only(monkeypatch):
    st = program.Station(robot="ur10e")
    CS.set_fanuc_frame(st, "fanuc_uframe", 0)
    CS.set_fanuc_frame(st, "fanuc_utool", 2)
    got = _opts_of_write(monkeypatch, st, "fanuc")
    assert got["fanuc_uframe"] == 0 and got["fanuc_utool"] == 2
    got = _opts_of_write(monkeypatch, st, "krl")
    assert "fanuc_uframe" not in got and "fanuc_utool" not in got
    # an option given to the post wins over the cell's value for that post
    got = {}

    def write_files(recs, d, **opts):
        got.update(opts)
        raise ValueError("TEST stop")
    monkeypatch.setattr(post, "write_files", write_files)
    with pytest.raises(program.PostRefused):
        program.write_checked(st, program.load_robot("ur10e"), [post.Rec("start", {"name": "P"}), post.Rec("end")],
                              "fanuc", production=False, fanuc_utool=5)
    assert got["fanuc_utool"] == 5


def test_frames_outside_the_writers_ranges_are_not_kept():
    st = program.Station(robot="ur10e")
    for key, bad in (("fanuc_uframe", -1), ("fanuc_utool", 0), ("fanuc_utool", post_fanuc.FRAME_MAX + 1),
                     ("fanuc_uframe", True), ("fanuc_uframe", 1.5)):
        with pytest.raises(ValueError):
            CS.set_fanuc_frame(st, key, bad)
        assert st.cell_post is None
    st.cell_post = {"fanuc_utool": 0}                 # set behind the page: the post refuses, never drops it
    with pytest.raises(program.PostRefused, match="fanuc_utool"):
        program.cell_post_options(st, "fanuc")
    CS.set_fanuc_frame(program.Station(robot="ur10e"), "fanuc_uframe", None)     # not set: nothing stored


def test_the_page_fields_set_and_clear_the_frames(tmp_path):
    from PySide6.QtWidgets import QApplication
    from lithocam.studio import app as A
    A.offscreen_guard()
    QApplication.instance() or QApplication([])
    from lithocam.studio.cell_setup_ui import CellSetupPage
    st = program.Station(robot="ur10e")
    p = CellSetupPage()
    p.set_station(st)
    p.fanuc["fanuc_uframe"].setValue(3)
    p.fanuc["fanuc_utool"].setValue(1)
    assert st.cell_post == {"fanuc_uframe": 3, "fanuc_utool": 1}
    d = CS.load_cell(CS.save_cell(st, tmp_path / "c"))
    assert d["fields"]["cell_post"] == {"fanuc_uframe": 3, "fanuc_utool": 1}
    p.fanuc["fanuc_utool"].setValue(p.fanuc["fanuc_utool"].minimum())        # "not set"
    assert st.cell_post == {"fanuc_uframe": 3}
    p.close()
