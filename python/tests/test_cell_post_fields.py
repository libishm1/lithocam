"""The cell's post data on the Cell setup page and in .lcc.json (Station.cell_post): the routines call steps may name
(paged posts round 8: a declared routine list, no default names) and, for FANUC, the user and tool frame numbers."""
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from lithocam import post  # noqa: E402
from lithocam.studio import cell_setup as CS  # noqa: E402
from lithocam.studio import program  # noqa: E402


def _calls(name="GRIP"):
    return [post.Rec("start", {"name": "Program1"}),
            post.Rec("movej", {"q": [0.0, -1.5708, 1.5708, 0.0, 0.5, 0.0]}),
            post.Rec("call", {"name": name}), post.Rec("end")]


def _opts_of_write(monkeypatch, st, dialect, robot="kr120"):
    got = {}

    def write_files(recs, d, **opts):
        got.update(opts)
        raise ValueError("TEST stop")
    monkeypatch.setattr(post, "write_files", write_files)
    with pytest.raises(program.PostRefused, match="TEST stop"):
        program.write_checked(st, program.load_robot(robot), _calls(), dialect, production=False)
    return got


def test_parse_and_text_of_the_cell_routines_field():
    assert CS.parse_routines("GRIP(num, bool); OPEN_CLAMP()") == {"GRIP": ["num", "bool"], "OPEN_CLAMP": []}
    assert CS.parse_routines("  ") == {}
    assert CS.routines_text({"GRIP": ["num", "bool"], "OPEN_CLAMP": []}) == "GRIP(num, bool); OPEN_CLAMP()"
    for bad in ("GRIP", "GRIP(num; OPEN()", "1X()", "A(); A()"):
        with pytest.raises(ValueError):
            CS.parse_routines(bad)


def test_the_cell_routines_reach_the_writer_and_a_call_needs_them(monkeypatch):
    st = program.Station(robot="kr120")
    CS.set_cell_routines(st, "GRIP()")
    assert st.cell_post == {"routines": {"GRIP": []}}
    assert _opts_of_write(monkeypatch, st, "krl")["routines"] == {"GRIP": []}
    monkeypatch.undo()
    # the writer's own rule: a call names a declared routine; with the cell's list it posts, without it it refuses
    assert "GRIP()" in "".join(post.write_files(_calls(), "krl", routines={"GRIP": []}))
    with pytest.raises(ValueError):
        post.write_files(_calls(), "krl")


def test_a_routine_list_the_dialect_refuses_is_not_kept():
    st = program.Station(robot="kr120")
    for bad in ("BAS()", "GRIP(float)"):            # a KRL built-in; an argument type that is not num, bool, string
        with pytest.raises(ValueError):
            CS.set_cell_routines(st, bad)
        assert st.cell_post is None
    st.cell_post = {"routines": {"BAS": []}}         # set behind the page's back: the post refuses, never drops it
    with pytest.raises(program.PostRefused, match="cell_post"):
        program.cell_post_options(st, "krl")
    st.cell_post = {"routines": {}, "speed": 3}      # an unknown key refuses too
    with pytest.raises(program.PostRefused, match="unknown key"):
        program.cell_post_options(st, "krl")


def test_the_cell_file_keeps_the_routines_and_checks_them(tmp_path):
    st = program.Station(robot="kr120")
    CS.set_cell_routines(st, "GRIP(num)")
    p = CS.save_cell(st, tmp_path / "c")
    d = CS.load_cell(p)
    assert d["fields"]["cell_post"] == {"routines": {"GRIP": ["num"]}}
    st2 = program.Station(robot="kr120")
    CS.apply_cell(st2, d, str(p))
    assert st2.cell_post == {"routines": {"GRIP": ["num"]}}
    d["fields"]["cell_post"] = {"routines": {"BAS": []}}
    with pytest.raises(CS.CellFileError, match="cell_post"):
        CS.check_cell(d)


def test_the_page_field_sets_the_routines(monkeypatch):
    from PySide6.QtWidgets import QApplication
    from lithocam.studio import app as A
    A.offscreen_guard()
    QApplication.instance() or QApplication([])
    from lithocam.studio.cell_setup_ui import CellSetupPage
    st = program.Station(robot="kr120")
    p = CellSetupPage()
    p.set_station(st)
    p.routines.setText("GRIP(num, bool)")
    p._set_routines()
    assert st.cell_post == {"routines": {"GRIP": ["num", "bool"]}}
    p.routines.setText("BAS()")
    p._set_routines()
    assert st.cell_post == {"routines": {"GRIP": ["num", "bool"]}} and "Not kept" in p.routines_lbl.text()
    p.close()
