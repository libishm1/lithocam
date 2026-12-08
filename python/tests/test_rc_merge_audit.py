# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The S2 findings of the merge audit of rc/0.1.0a3 at 0eb95cc (handoffs/rc_merge_audit.md, task 089), each with its
planted-fault proof: (1) a UR machine program named *_SIMONLY posted the EXAMPLE tool acceleration unmarked; (2) the UR
tool acceleration took EXAMPLE or estimated sources, 0, 1e9 and 10**400; (3) G-code table I/O dwells skipped the wait
rule (G4 P-5, Pnan, P99999); (4) the FANUC writer kept its own one-day wait bound beside the shared 16384 s rule."""
import math

import numpy as np
import pytest

from lithocam import post, post_fanuc  # noqa: E402
from lithocam.studio import program  # noqa: E402
from cable_example import FIXTURE_NOTE, fixture_robot  # noqa: E402


def _ur_station(la="missing"):
    st = fixture_robot(program.Station(robot="ur10e"))
    cp = dict(st.cell_post or {})
    if la == "missing":
        cp.pop("ur_linear_accel", None)
    else:
        cp["ur_linear_accel"] = la
    st.cell_post = cp
    return st


def _recs(name, banner=False):
    head = [post.Rec("comment", {"text": "SIMULATION ONLY - NOT FOR MACHINING - test banner"})] if banner else []
    return [post.Rec("start", {"name": name})] + head + [post.Rec("movej", {"q": [0.0] * 6}), post.Rec("end")]


# ---------------------------------------------------------------- 1: the _SIMONLY name alone is not a SIMULATION ONLY post
def test_a_machine_program_named_simonly_without_the_banner_is_a_machine_post():
    st = _ur_station()
    for name in ("Cut1", "Cut_SIMONLY"):                 # planted: the name alone (until 2026-12-07 it posted a=0.5)
        with pytest.raises(program.PostRefused, match="no tool acceleration entered"):
            program.ur_accel(st, _recs(name), {})
    opts, head = program.ur_accel(st, _recs("Cut_SIMONLY", banner=True), {})      # the gate's SIMULATION ONLY post
    assert opts["linear_accel"] == program.UR_ACCEL_EXAMPLE_LINEAR and any("EXAMPLE VALUES" in h for h in head)


# ---------------------------------------------------------------- 2: the UR tool acceleration's source and value
@pytest.mark.parametrize("src", ["EXAMPLE", "estimated from a forum post", "Example data sheet"])
def test_an_example_or_estimated_tool_acceleration_never_satisfies_a_machine_post(src):
    st = _ur_station({"m_s2": 0.5, "source": src})
    with pytest.raises(program.PostRefused, match="EXAMPLE or estimated value"):
        program.ur_accel(st, _recs("Cut1"), {})
    opts, head = program.ur_accel(st, _recs("Cut1_SIMONLY", banner=True), {})
    assert opts["linear_accel"] == 0.5 and any("EXAMPLE VALUES: movel/movep a=0.5" in h for h in head), head
    ok = _ur_station({"m_s2": 1.25, "source": FIXTURE_NOTE})                       # control: entered with a source
    assert program.ur_accel(ok, _recs("Cut1"), {}) == ({"joint_accel": pytest.approx(ok.joint_accel),
                                                        "linear_accel": 1.25}, [])


@pytest.mark.parametrize("bad", [0.0, -1.0, 1e9, float("nan"), float("inf"), True, 10 ** 400, "1.0", None])
def test_a_tool_acceleration_that_is_not_a_real_number_over_0_and_bounded_is_refused(bad):
    assert program.cell_post_problems({"ur_linear_accel": {"m_s2": bad, "source": FIXTURE_NOTE}}, "ur10e")
    st = _ur_station({"m_s2": bad, "source": FIXTURE_NOTE})
    with pytest.raises(program.PostRefused):
        program.ur_accel(st, _recs("Cut1"), {})
    if bad is None:
        return
    for k in ("joint_accel", "linear_accel"):                      # the post's own option: checked, never written
        with pytest.raises(program.PostRefused, match=k):
            program.ur_accel(_ur_station({"m_s2": 1.0, "source": FIXTURE_NOTE}), _recs("Cut1"), {k: bad})
        with pytest.raises(ValueError, match=k):
            post.write(_recs("Cut1"), "urscript", **{k: bad})
    assert "a=1.0" in post.write(_recs("Cut1"), "urscript", joint_accel=1.0)           # control


# ---------------------------------------------------------------- 3: G-code table I/O dwells
@pytest.mark.parametrize("v", [99999.0, -5.0, float("nan"), True, 16384.5])
def test_a_gcode_table_io_dwell_follows_the_wait_rule(v):
    from test_post_record_kinds import gcode_program, machine
    mc = machine("generic_3axis.json")

    def table(s):
        return post.Rec("table", {"deg": 90.0, "driven": "io", "ops": [["dwell", s]]})
    with pytest.raises(ValueError, match="cell I/O dwell action waits"):
        post.write_gcode(gcode_program([table(v)]), mc)
    assert "G4 P" in "".join(post.write_gcode(gcode_program([table(1.5)]), mc))       # control


# ---------------------------------------------------------------- 4: one wait bound for every writer
def test_the_fanuc_writer_has_the_shared_wait_bound():
    from lithocam.posts_compat import adapter
    assert post_fanuc.WAIT_MAX_S == post.WAIT_MAX_S == adapter.WAIT_MAX_S == 16384.0
    assert math.isclose(post.WAIT_MAX_S, 2.0 ** 14)
    assert np.float32(post.WAIT_MAX_S) == post.WAIT_MAX_S
    from test_post_record_kinds import robot_program as _rp

    def robot_program(extra):          # with a speed record: FANUC J and L moves state their speed
        r = _rp(extra)
        return r[:2] + [post.Rec("speed", {"linear": 100.0, "joint": 0.5})] + r[2:]
    opts = {"fanuc_uframe": 1, "fanuc_utool": 2, "fanuc_j23": 0, "fanuc_j23_source": FIXTURE_NOTE}   # TEST values

    def table(s):
        return post.Rec("table", {"deg": 90.0, "driven": "io", "ops": [["dwell", s]]})
    for s in (20000.0, 16384.5):          # planted: a table I/O dwell past 2^14 s (posted WAIT 20000.00(sec) before)
        with pytest.raises(ValueError, match="waits"):
            post.write(robot_program([table(s)]), "fanuc", **opts)
        with pytest.raises(ValueError, match="waits"):
            post.write(robot_program([post.Rec("dwell", {"seconds": s})]), "fanuc", **opts)
    assert "WAIT 1.50(sec)" in post.write(robot_program([table(1.5)]), "fanuc", **opts)              # control
