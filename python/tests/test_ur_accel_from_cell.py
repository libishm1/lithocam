"""URScript a= from the cell, never the writer's defaults (readiness integration item, owner starter policy
2026-12-06): movej a= is Station.joint_accel (entered), movel / movep a= is the cell's tool acceleration with its
source; a machine post refuses without them; a SIMULATION ONLY post uses EXAMPLE values and says so."""
import pytest

from lithocam import post
from lithocam.studio import cell_setup as CS
from lithocam.studio import program

Q = [0.0, -1.5708, 1.5708, -1.5708, -1.5708, 0.0]


def _recs(name="Program1"):
    robot = program.load_robot("ur10e")
    T = robot.tcp(Q)
    return [post.Rec("start", {"name": name}), post.Rec("tool", {"id": "T1", "tcp": [[1, 0, 0, 0], [0, 1, 0, 0],
                                                                                       [0, 0, 1, 0], [0, 0, 0, 1]],
                                                                 "mass": 2.0}),
            post.Rec("movej", {"q": Q}), post.Rec("movel", {"q": Q, "pose": T.tolist(), "v": 10.0}), post.Rec("end")]


def _station(joint=None, linear=None):
    st = program.Station(robot="ur10e")
    st.joint_accel = joint
    if linear is not None:
        CS.set_ur_linear_accel(st, linear, "data sheet (TEST fixture)")
    return st


def test_the_machine_post_takes_both_accelerations_from_the_cell():
    got, head = program.ur_accel(_station(2.5, 1.2), _recs(), {})
    assert got == {"joint_accel": 2.5, "linear_accel": 1.2} and head == []
    got, _ = program.ur_accel(_station([3.0, 2.0, 4.0, 5.0, 5.0, 5.0], 1.2), _recs(), {})
    assert got["joint_accel"] == 2.0                      # the least axis value: UR's a= drives the leading axis
    got, _ = program.ur_accel(_station(), _recs(), {"joint_accel": 0.7, "linear_accel": 0.3})
    assert got == {}                                      # the post's own options are kept


@pytest.mark.parametrize("joint, linear, field", [(None, 1.2, "joint_accel"), (2.5, None, "cell_post")])
def test_a_machine_post_without_them_is_refused(joint, linear, field):
    with pytest.raises(program.PostRefused) as e:
        program.ur_accel(_station(joint, linear), _recs(), {})
    assert e.value.place == ("station", {"name": field}) and e.value.sim_only


def test_a_simulation_only_post_says_example():
    # the gate's SIMULATION ONLY post: the _SIMONLY name and a SIMULATION ONLY banner in the header (merge audit S2:
    # the name alone is a machine post, test_rc_merge_audit)
    r = _recs("Program1_SIMONLY")
    r.insert(1, post.Rec("comment", {"text": "SIMULATION ONLY - NOT FOR MACHINING - TEST banner"}))
    got, head = program.ur_accel(_station(), r, {})
    assert got["linear_accel"] == program.UR_ACCEL_EXAMPLE_LINEAR and got["joint_accel"] > 0
    assert len(head) == 2 and all(h.startswith("EXAMPLE VALUES") for h in head)


def test_the_posted_program_carries_the_cells_values_and_reads_back():
    st = _station(2.5, 1.2)
    done = program.write_checked(st, program.load_robot("ur10e"), _recs(), "urscript", production=False)
    assert "a=2.5," in done.text and "a=1.2," in done.text
    assert "a=1.0," not in done.text and "a=0.5," not in done.text
    with pytest.raises(program.PostRefused, match="tool acceleration"):
        program.write_checked(_station(2.5), program.load_robot("ur10e"), _recs(), "urscript", production=False)


def test_the_tool_acceleration_needs_its_source():
    st = program.Station(robot="ur10e")
    for v, src in ((1.2, ""), (0.0, "data sheet"), (float("nan"), "data sheet"), (True, "data sheet")):
        with pytest.raises(ValueError):
            CS.set_ur_linear_accel(st, v, src)
        assert st.cell_post is None
