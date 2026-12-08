# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Links between cuts sampled by joint step (program._sample_links_joint) and checked by continuous collision
(robot.Cell.in_collision_swept): never denser than the old 5 mm sampling, every joint step within LINK_JOINT_DEG,
and a link through an obstacle, the stock or the table is still caught."""
import math

import pytest

from cable_example import EXAMPLE_CABLE, example_cable  # noqa: E402,F401

np = pytest.importorskip("numpy")
from lithocam.studio import program  # noqa: E402
from lithocam.studio.analytic_ik import solve_path  # noqa: E402
from needs_core import needs_core  # noqa: E402


def _relief_moves():
    """A raster-like path over a 600 mm panel: feeds along x at z = 30, rapids up, across and down between rows."""
    mv = [("rapid", np.array([0.0, 0.0, 80.0]))]
    for r, y in enumerate(np.arange(0.0, 601.0, 150.0)):
        xs = (0.0, 600.0) if r % 2 == 0 else (600.0, 0.0)
        mv.append(("rapid", np.array([xs[0], y, 40.0])))
        mv.append(("plunge", np.array([xs[0], y, 30.0])))
        for x in np.linspace(xs[0], xs[1], 61):
            mv.append(("feed", np.array([x, y, 30.0])))
        mv.append(("rapid", np.array([xs[1], y, 80.0])))
    return mv


@pytest.mark.parametrize("name,xyz", [("kr120", [1.1, -0.3, 0.7]), ("ur10e", [0.4, -0.3, 0.0]),
                                      ("irb6700", [1.6, -0.3, 0.3])])
def test_links_sampled_by_joint_step_never_denser_and_within_the_step(name, xyz):
    robot = program.load_robot(name)
    robot.tcp_offset = np.eye(4)
    robot.tcp_offset[2, 3] = 0.25
    wk = program.transform(xyz, [0, 0, 0])
    mv = _relief_moves()
    old = program._sample_links(mv, 5.0)
    new = program._sample_links_joint(robot, wk, mv, program.HOME[name], 5.0)
    assert len(new) < len(old)
    # every move of the path is still there, in order, and nothing is added to the cuts
    it = iter(new)
    assert all(any(m is x for x in it) for m in mv)
    assert sum(m[0] == "feed" for m in new) == sum(m[0] == "feed" for m in mv)
    # inserted link points lie on the straight segment of their link (the TCP between samples is that line)
    ids = {id(m) for m in mv}
    orig = [k for k, m in enumerate(new) if id(m) in ids]
    for k0, k1 in zip(orig, orig[1:]):
        a, b = np.asarray(new[k0][1], float), np.asarray(new[k1][1], float)
        for m in new[k0 + 1:k1]:
            p = np.asarray(m[1], float)
            assert m[0] == new[k1][0] and np.linalg.norm(np.cross(b - a, p - a)) / np.linalg.norm(b - a) < 1e-9
    qs, oks = solve_path(robot, [program.down_pose(wk, m[1]) for m in new], program.HOME[name])
    assert all(oks)
    steps = [float(np.max(np.abs(qs[k] - qs[k - 1]))) for k in range(1, len(new)) if new[k][0] in ("rapid", "plunge")]
    assert max(steps) <= math.radians(program.LINK_JOINT_DEG) + 1e-6


def test_old_sampling_switch(monkeypatch):
    robot = program.load_robot("kr120")
    wk = program.transform([1.1, -0.3, 0.7], [0, 0, 0])
    mv = _relief_moves()
    monkeypatch.setenv("LITHOCAM_LINKS", "mm")
    assert len(program._sample_links_joint(robot, wk, mv, program.HOME["kr120"], 5.0)) == \
        len(program._sample_links(mv, 5.0))


def _disc_comb(monkeypatch, links):
    from pathlib import Path
    from lithocam.studio import api
    if links:
        monkeypatch.setenv("LITHOCAM_LINKS", links)
    else:
        monkeypatch.delenv("LITHOCAM_LINKS", raising=False)
    stn = Path(__file__).resolve().parents[2] / "examples" / "studio" / "disc_comb_ur10e.lcs.json"
    s = api.Session.open(stn)
    example_cable(s, wide=True)   # EXAMPLE: the plan turns the wrist past 270 deg (tests/cable_example.py)
    return s, s.simulate(s.station.programs[0].name)


@needs_core
def test_links_post_as_their_corners(monkeypatch):
    """A link posts as its corner points, not as its check samples (URSim: a link posted as 5 mm samples ran at
    41 mm/s of a posted 250 mm/s). Every simulated link sample lies on the straight line between two consecutive
    posted points, the cuts post as before, and the old posting (LITHOCAM_LINKS=mm) posted every sample."""
    s, r = _disc_comb(monkeypatch, "")
    assert r.ok and not r.errors
    recs = [x for x in r.expansion.records if x.kind in ("movej", "movel")]
    links = [x for x in recs if x.kind == "movel" and not x.data.get("cut")]
    seg = next(sg for sg in r.expansion.segments if sg.label.startswith("Disc"))
    n_link_samples = int((~np.asarray(seg.feed, bool)).sum())
    assert 0 < len(links) < n_link_samples / 2
    # the TCP of every link sample is on the posted polyline (straight moves between the posted points); where the
    # planner's joint step exceeds 2 deg the simulation adds joint-interpolated samples, within a chord (< 0.5 mm)
    P = np.array([np.asarray(x.data["pose"])[:3, 3] for x in recs if "pose" in x.data])
    A, B = P[:-1], P[1:]
    AB = B - A
    L2 = np.maximum((AB * AB).sum(1), 1e-18)
    for pt in seg.tcp[~np.asarray(seg.feed, bool)][1:]:
        t = np.clip(((pt - A) * AB).sum(1) / L2, 0.0, 1.0)
        d = np.linalg.norm(A + AB * t[:, None] - pt, axis=1).min()
        assert d < 5e-4, d        # samples the simulation adds at <= 2 deg joint steps sit within a chord of it
    cuts_new = sum(1 for x in recs if x.data.get("cut"))
    s2, r2 = _disc_comb(monkeypatch, "mm")
    recs2 = [x for x in r2.expansion.records if x.kind in ("movej", "movel")]
    links2 = [x for x in recs2 if x.kind == "movel" and not x.data.get("cut")]
    assert len(links2) > 3 * len(links)
    assert sum(1 for x in recs2 if x.data.get("cut")) == cuts_new
    # the shipped example holds EXAMPLE cell data (link limits, unwind pose, spindle sizes), which blocks a machine post
    # (owner decision 2026-12-06): the links are counted in its SIMULATION ONLY post
    text = s.post(s.station.programs[0].name, collisions=False, allow_no_collisions=True, sim_only=True)
    assert text.count("movel(") >= len(links)


@needs_core
def test_a_link_below_the_stock_is_still_an_error():
    """A linear move to a pose under the stock bottom: the below-stock guard still refuses the program."""
    robot = program.load_robot("kr120")
    st = program.Station(robot="kr120", work_xyz=[1.1, -0.3, 0.7])
    st.stock = {"xmin": 0, "xmax": 600, "ymin": 0, "ymax": 600, "zmin": 0, "zmax": 63}
    W = st.work_frame()
    q0 = np.asarray(program.HOME["kr120"], float)
    low = program.down_pose(W, [300.0, 300.0, -60.0])
    prog = program.Program("P", [program.Step("movej", {"joints": list(np.degrees(q0))}),
                                 program.Step("movel", {"pose": low.tolist()})])
    ex = program.expand(st, robot, prog, {})
    assert any("below the bottom of the stock" in e for e in ex.errors), ex.errors


robot_mod = pytest.importorskip("lithocam.robot", reason="tesseract-robotics not installed", exc_type=ImportError)


def test_a_link_through_an_obstacle_is_caught_between_clear_samples():
    """Two link samples 60 degrees of axis 1 apart, both clear of a thin wall that the arm sweeps through between
    them: the discrete check at the samples passes, the continuous check of the link segment does not."""
    from lithocam.studio.planner import TesseractBackend
    cell = robot_mod.Cell("kr120")
    q0 = np.radians([0, -90, 90, 0, 30, 0])
    T = cell.fk(q0)
    cell.add_box_obstacle("wall", (0.6, 0.01, 0.6), (T[0, 3], 0.0, T[2, 3]))
    be = TesseractBackend(cell)
    qa, qb = q0.copy(), q0.copy()
    qa[0], qb[0] = math.radians(-30), math.radians(30)
    assert not be.in_collision(qa) and not be.in_collision(qb) and be.in_collision(q0)
    assert be.in_collision_swept(qa, qb)
    moves = [("rapid", np.zeros(3)), ("rapid", np.ones(3))]
    oks = [True, True]
    assert program._swept_links(be, [qa, qb], moves, oks) == 1 and oks == [True, False]
    # a clear link stays clear
    qc = q0.copy()
    qc[0] = math.radians(-60)
    oks = [True, True]
    assert program._swept_links(be, [qc, qa], moves, oks) == 0 and oks == [True, True]
    # feed segments are swept-checked too (program._swept_links, 2026-12-06: links, approaches and cuts alike; a
    # "feed" move into or along a cut was never checked before)
    oks = [True, True]
    assert program._swept_links(be, [qa, qb], [("feed", np.zeros(3)), ("feed", np.ones(3))], oks) == 1
    assert oks == [True, False]


def test_a_link_through_the_table_is_caught():
    """A table top (a flat box, 20 mm thick, 50 mm deep) through the flange where axis 1 passes zero: a link from
    -25 to +25 degrees of axis 1 is clear at both samples and is caught between them; the same table 0.5 m above
    the arm is clear."""
    from lithocam.studio.planner import TesseractBackend
    cell = robot_mod.Cell("kr120")
    q0 = np.radians([0, -90, 90, 0, 30, 0])
    T = cell.fk(q0)
    cell.add_box_obstacle("table", (0.3, 0.05, 0.02), (T[0, 3], 0.0, T[2, 3]))
    be = TesseractBackend(cell)
    qa, qb = q0.copy(), q0.copy()
    qa[0], qb[0] = math.radians(-25), math.radians(25)
    assert not be.in_collision(qa) and not be.in_collision(qb) and be.in_collision(q0)
    assert be.in_collision_swept(qa, qb)
    cell2 = robot_mod.Cell("kr120")
    cell2.add_box_obstacle("table", (0.3, 0.05, 0.02), (T[0, 3], 0.0, T[2, 3] + 0.5))
    assert not TesseractBackend(cell2).in_collision_swept(qa, qb)
