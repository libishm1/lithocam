# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Saved results and replayed programs (studio.result, studio.replay): a result file round-trips the solved plan and
its stock run exactly, refuses (or marks stale) another station or program, and a posted RAPID, KRL or URScript
program reads back into the planned joints and table angles within the post's rounding."""
import math
import struct
from pathlib import Path

import pytest

from cable_example import EXAMPLE_CABLE, example_cable  # noqa: E402,F401

np = pytest.importorskip("numpy")
try:
    from lithocam.studio.core import lc  # noqa: F401
except ImportError:
    pytest.skip("_lithocam not built (bindings/); set LITHOCAM_CORE", allow_module_level=True)

from lithocam import post  # noqa: E402
from lithocam.studio import api, program, replay, result  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SUFFIX = {"rapid": ".mod", "krl": ".src", "urscript": ".script"}
# rounding of a posted joint: RAPID and KRL write degrees with 4 decimals, lithocam's noted joints and URScript
# write radians with 6 decimals
JOINT_TOL = {"rapid": math.radians(0.5e-4) + 1e-12, "krl": math.radians(0.5e-4) + 1e-12, "urscript": 0.5e-6 + 1e-12}


def write_dome_stl(path, n=16, size=60.0, h=12.0):
    xs = np.linspace(-size / 2, size / 2, n + 1)
    Z = lambda x, y: h * max(0.0, 1 - (x * x + y * y) / (size / 2) ** 2)   # noqa: E731
    tris = []
    for i in range(n):
        for j in range(n):
            a, b = (xs[i], xs[j], Z(xs[i], xs[j])), (xs[i + 1], xs[j], Z(xs[i + 1], xs[j]))
            c, d = (xs[i + 1], xs[j + 1], Z(xs[i + 1], xs[j + 1])), (xs[i], xs[j + 1], Z(xs[i], xs[j + 1]))
            tris += [(a, b, c), (a, c, d)]
    with open(path, "wb") as f:
        f.write(b"\0" * 80 + struct.pack("<I", len(tris)))
        for t in tris:
            f.write(struct.pack("<12fH", 0, 0, 0, *[c for p in t for c in p], 0))


WORK = {"ur10e": [0.55, 0.15, 0.05], "kr120": [1.6, 0.0, 0.3], "irb6700": [1.8, 0.0, 0.4]}
NATIVE = {"ur10e": "urscript", "kr120": "krl", "irb6700": "rapid"}


def dome_session(tmp_path, robot="ur10e"):
    stl = tmp_path / "dome.stl"
    write_dome_stl(stl)
    s = api.Session(robot, material="granite")
    s.load_part(stl, stock_margin=3.0)
    s.set_work_frame(WORK[robot])
    s.add_target("approach", joints=np.degrees(program.HOME[robot]).tolist())
    p = s.program("Program1")
    p.add("set_tool", tool="W7")
    p.add("movej", target="approach", speed=20.0)
    p.add("raster", tool="W7", stepover=12.0, feed=600.0)
    p.add("movej", target="approach")
    s.save(tmp_path / "dome.lcs.json")
    return example_cable(s)


def _same_segments(a, b):
    assert len(a.segments) == len(b.segments)
    for x, y in zip(a.segments, b.segments):
        assert (x.step, x.label, x.tool) == (y.step, y.label, y.tool)
        assert x.yaw == y.yaw
        for f in ("q", "feed", "ok", "tcp", "tcp_offset"):
            assert np.array_equal(getattr(x, f), getattr(y, f)), f
        assert (x.e1 is None) == (y.e1 is None)
        if x.e1 is not None:
            assert np.array_equal(x.e1, y.e1)
        assert (x.guard is None) == (y.guard is None)


# ---------------------------------------------------------------- result files
def test_result_round_trips_plan_records_and_stock_run(tmp_path):
    s = dome_session(tmp_path)
    r = s.simulate("Program1")
    assert r.ok, r.summary()
    path = s.save_result("Program1", stock=True, cell_mm=4.0)
    assert path == str(tmp_path / "dome.Program1.lcr.npz")
    got = s.open_result(path)
    assert not got.stale and got.header["version"] == result.VERSION and got.header["format"] == result.FORMAT
    ex = got.expansion
    _same_segments(r.expansion, ex)
    assert np.array_equal(ex.joints(), r.expansion.joints())
    assert ex.key == r.expansion.key and ex.messages == r.expansion.messages and ex.ops == r.expansion.ops
    assert ex.origin.startswith("result ")
    # the post records survive: the same program text is written from the loaded result
    assert post.write(ex.records, "urscript", **program.post_options("ur10e", "urscript")) == \
        post.write(r.expansion.records, "urscript", **program.post_options("ur10e", "urscript"))
    links = [sh for sh in got.header["segments"] if sh["link"]]
    assert all(sh["label"].startswith("transition to") for sh in links)
    # the stock run: snapshots, per-cut records and the final grid
    run = got.stock_run
    assert run is not None and len(run.frames) >= 2 and len(run.steps) > 0
    from lithocam.studio import process
    want = process.simulate_stock(s.station, s.robot, r.expansion, s._tool_map(), cell_mm=4.0)
    assert [f[0] for f in run.frames] == [f[0] for f in want.frames]
    assert np.allclose(run.frames[-1][1], want.frames[-1][1], atol=1e-4)
    assert np.array_equal(run.frames[-1][2], want.frames[-1][2])
    assert np.array_equal(run.stock.sdf, want.stock.sdf)
    assert np.allclose(run.removed, want.removed) and math.isclose(run.total_removed, want.total_removed)
    assert [c.tool for c in run.steps] == [c.tool for c in want.steps]
    assert np.allclose([c.p1 for c in run.steps], [c.p1 for c in want.steps])
    assert run.frame_at(run.frames[-1][0]) == len(run.frames) - 1


def test_result_refuses_another_program_or_station_unless_stale(tmp_path):
    s = dome_session(tmp_path)
    path = s.save_result("Program1")
    s.program("Program1").set(2, stepover=10.0)                    # step 3 changed
    with pytest.raises(api.ApiError, match=r"step\(s\) 3 changed"):
        s.open_result(path)
    got = s.open_result(path, allow_stale=True)
    assert got.stale and got.expansion.key == "" and "step(s) 3" in got.reasons[0]
    assert got.expansion.messages[0].startswith("STALE")
    s.program("Program1").set(2, stepover=12.0)                    # back as it was: fresh again
    assert not s.open_result(path).stale
    s.set_work_frame([0.6, 0.15, 0.05])
    with pytest.raises(api.ApiError, match="station changed"):
        s.open_result(path)
    other = api.Session("kr120")
    with pytest.raises(api.ApiError, match="made for the ur10e"):
        other.open_result(path)
    unsaved = api.Session("ur10e")
    unsaved.program("Program1")
    with pytest.raises(api.ApiError, match="no station file"):
        unsaved.save_result("Program1")


def test_result_keeps_the_table_angle_per_sample(tmp_path):
    st = program.Station.load(ROOT / "examples" / "studio" / "wire_turntable_kr120.lcs.json")
    st.turntable = dict(st.turntable, driven="e1")
    prog = program.Program("T", [program.Step("movej", {"joints": [0.0, -90.0, 90.0, 0.0, 28.6, 0.0]}),
                                 program.Step("setup", {"yaw": 45.0}),
                                 program.Step("movej", {"joints": [10.0, -80.0, 90.0, 0.0, 28.6, 0.0]})])
    st.programs = [prog]
    ex = program.expand(st, program.load_robot("kr120"), prog, {}, None)
    assert not ex.errors
    f = result.save(tmp_path / "t.lcr.npz", st, prog, ex)
    got = result.open_result(f, st)
    _same_segments(ex, got.expansion)
    e = np.concatenate([s.e1 for s in got.expansion.segments])
    assert abs(math.degrees(e[-1]) - 45.0) < 1e-9
    assert post.write(got.expansion.records, "krl") == post.write(ex.records, "krl")


# ---------------------------------------------------------------- replaying posted programs
@pytest.mark.parametrize("robot", ["ur10e", "kr120", "irb6700"])
def test_posted_program_replays_to_the_planned_joints(tmp_path, robot):
    s = dome_session(tmp_path, robot)
    r = s.simulate("Program1")
    assert r.ok, r.summary()
    dialect = NATIVE[robot]
    f = tmp_path / ("Program1" + SUFFIX[dialect])
    s.post("Program1", dialect, path=f, collisions=False, allow_no_collisions=True, allow_unknown_payload=True)
    got = s.replay(f)
    ex = got.expansion
    assert ex.key == "" and ex.origin.startswith("posted ")
    want = [rec.data["q"] for rec in r.expansion.records if rec.kind in ("movej", "movel")]
    back = replay.targets(ex)
    assert len(back) == len(want)
    err = np.max(np.abs(np.asarray(back) - np.asarray(want)))
    assert err <= JOINT_TOL[dialect], err
    # the samples between targets are at most 2 degrees apart, like the studio's simulation
    q = ex.joints()
    assert np.max(np.abs(np.diff(q, axis=0))) <= math.radians(2) + 1e-9
    assert any(seg.feed.any() for seg in ex.segments) and any(not seg.feed.any() for seg in ex.segments)
    assert got.unreachable == 0
    # a linear move programmed at the station's link speed or faster is a link, slower is a cut
    planned = [rec for rec in r.expansion.records if rec.kind in ("movej", "movel")]
    replayed = [rec for rec in ex.records if rec.kind in ("movej", "movel")]
    rapid = s.station.rapid_speed
    checked = 0
    for w, b in zip(planned, replayed):
        if w.kind == "movel" and w.data.get("pose") is not None and w.data.get("v"):
            assert b.data["cut"] == (float(w.data["v"]) < rapid), (w.data["v"], b.data)
            checked += 1
    assert checked > 0
    # without lithocam's noted joints every Cartesian target is solved by IK: the same joints (nearest branch) and
    # the same TCP pose within the post's rounding (0.001 mm, 6-decimal orientation)
    prog = replay.read_program(f)
    n_cart = sum(1 for m in prog.motions if m.pose is not None)
    assert n_cart > 0
    ik = replay.to_expansion(prog, s.robot, robot, ignore_comments=True)
    assert "{} by IK".format(n_cart) in ik.messages[0]
    assert ik.unreachable == 0
    err_ik = np.max(np.abs(np.asarray(replay.targets(ik)) - np.asarray(want)))
    assert err_ik < 1e-3, err_ik


@pytest.mark.parametrize("dialect", ["krl", "rapid"])
def test_posted_table_axis_replays(tmp_path, dialect):
    q = [0.1, -1.2, 1.3, 0.2, 0.5, -0.3]
    robot = "kr120" if dialect == "krl" else "irb6700"
    rb = program.load_robot(robot)
    T = rb.tcp(np.asarray(q) + 0.01)
    recs = [post.Rec("start", {"name": "e1test", "axes": {"e1": "turntable"}}),   # E1 declared (positioner fix 5)
            post.Rec("table", {"deg": 30.0, "driven": "e1"}),
            post.Rec("movej", {"q": q, "e1": 30.0}),
            post.Rec("movel", {"q": [v + 0.01 for v in q], "pose": T.tolist(), "cut": True, "v": 5.0, "e1": 32.5}),
            post.Rec("movej", {"q": q, "e1": -12.25}), post.Rec("end")]
    f = tmp_path / ("e1" + SUFFIX[dialect])
    f.write_text(post.write(recs, dialect))
    ex = replay.load_program(f, program.Station(robot=robot), rb)
    moves = [r for r in recs if r.kind in ("movej", "movel")]
    assert np.allclose(replay.targets(ex), [m.data["q"] for m in moves], atol=JOINT_TOL[dialect])
    assert [r.data["e1"] for r in ex.records if r.kind in ("movej", "movel")] == [30.0, 32.5, -12.25]
    e = np.concatenate([s.e1 for s in ex.segments])
    assert abs(math.degrees(e[-1]) + 12.25) < 1e-9
    assert np.max(np.abs(np.diff(e))) <= math.radians(2) + 1e-9      # the table turns in steps of <= 2 deg


def test_operator_table_turns_are_read_from_the_program(tmp_path):
    recs = [post.Rec("start", {"name": "op"}), post.Rec("movej", {"q": [0.0, -1.5, 1.5, -1.5, -1.5, 0.0]}),
            post.Rec("table", {"deg": 90.0}), post.Rec("movej", {"q": [0.1, -1.5, 1.5, -1.5, -1.5, 0.0]}),
            post.Rec("end")]
    for dialect in ("urscript", "krl", "rapid"):
        prog = replay.read_text(post.write(recs, dialect), dialect)
        ex = replay.to_expansion(prog, program.load_robot("ur10e"), "ur10e")
        assert math.isclose(math.degrees(ex.segments[-1].e1[-1]), 90.0), dialect
        assert math.isclose(ex.segments[0].e1[0], 0.0), dialect


def test_player_steps_through_an_expansion(tmp_path):
    s = dome_session(tmp_path)
    ex = s.simulate("Program1").expansion
    pl = replay.Player(ex, s.robot)
    q = ex.joints()
    assert len(pl) == len(q)
    for i in pl.frames(7):
        st = pl.state(i)
        assert np.array_equal(st["q"], q[i])
        assert np.allclose(st["tcp"], s.robot.link_transforms(q[i])[s.robot.tcp_link] @ st["tcp_offset"])
        assert ex.segments[st["segment"]].step == st["step"]
    fr = pl.frames(3)
    assert fr[0] == 0 and fr[-1] == len(q) - 1 and len(fr) == 3
