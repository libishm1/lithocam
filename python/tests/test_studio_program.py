# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Studio program expansion and posting: a raster-finishing program on a small dome, run on the UR10e and the
KR120 cells; the posted joint targets read back equal the expansion's; posts round-trip through the CL dialect."""
import math

import pytest

np = pytest.importorskip("numpy")
try:
    from lithocam.studio.core import lc  # noqa: F401  (the compiled core, built from bindings/)
except ImportError:
    pytest.skip("_lithocam not built (bindings/); set LITHOCAM_CORE", allow_module_level=True)

from lithocam import post  # noqa: E402
from lithocam.studio import cam, program  # noqa: E402


def dome(n=24, size=60.0, h=12.0):
    xs = np.linspace(-size / 2, size / 2, n + 1)
    Z = lambda x, y: h * max(0.0, 1 - (x * x + y * y) / (size / 2) ** 2)   # noqa: E731
    tris = []
    for i in range(n):
        for j in range(n):
            a = (xs[i], xs[j], Z(xs[i], xs[j]))
            b = (xs[i + 1], xs[j], Z(xs[i + 1], xs[j]))
            c = (xs[i + 1], xs[j + 1], Z(xs[i + 1], xs[j + 1]))
            d = (xs[i], xs[j + 1], Z(xs[i], xs[j + 1]))
            tris += [(a, b, c), (a, c, d)]
    return np.array(tris, dtype=float)


@pytest.fixture(scope="module")
def part():
    t = dome()
    return t, cam.trimesh(t)


@pytest.fixture(scope="module")
def tools():
    lib = lc.stone_tool_library()
    wood = lc.wood_tool_library()
    return {t.id: t for t in list(lib.tools) + list(wood.tools)}


def raster_program():
    return program.Program("Dome", [
        program.Step("set_tool", {"tool": "W7"}),
        program.Step("movej", {"joints": None}),
        program.Step("speed", {"linear": 50.0, "joint": 30.0}),
        program.Step("raster", {"tool": "W7", "stepover": 6.0, "tolerance": 0.05}),
        program.Step("io", {"mode": "set", "port": 2, "value": False}),
        program.Step("pause", {"seconds": 0.5}),
        program.Step("sand", {}),         # a planned step: posts as a comment, no generator yet
    ])


@pytest.mark.parametrize("robot_name,work", [("ur10e", [0.55, 0.15, 0.05]), ("kr120", [1.6, 0.0, 0.3])])
def test_raster_program_expands_and_posts(robot_name, work, part, tools):
    st = program.Station(robot=robot_name, work_xyz=work, stock=cam.stock_box(part[0], 3.0))
    robot = program.load_robot(robot_name)
    ex = program.expand(st, robot, raster_program(), tools, part)
    assert ex.unreachable == 0, ex.messages
    seg = [s for s in ex.segments if s.feed.any()][0]
    # every robot sample puts the TCP on the CL point with the tool axis down
    moves = cam.raster(part[0], part[1], tools["W7"], st.stock, stepover=6.0, tolerance=0.05)
    fm = [m for m in cam.simplify(moves, 0.05) if m[0] in ("feed", "plunge")]   # the step's tolerance is 0.05
    fq = seg.q[seg.feed]
    assert len(fq) == len(fm)                     # rapids are sampled finer; every cutting point is one sample
    W = st.work_frame()
    for (kind, p), q in zip(fm[::25], fq[::25]):
        T = robot.tcp(q)
        want = program.down_pose(W, p)
        assert np.linalg.norm(T[:3, 3] - want[:3, 3]) < 1e-5
        # the tool axis exactly down; the spin about it is the planner's (a spindle tool cuts the same at every spin:
        # program.start_branch keeps the start's arm configuration by it, 2026-12-07)
        assert np.linalg.norm(T[:3, 2] - want[:3, 2]) < 1e-5
    # posting: joint targets read back equal the records, for every dialect
    rec_q = [r.data["q"] for r in ex.records if r.kind in ("movej", "movel")]
    for dialect in ("urscript", "krl", "rapid", "cl"):
        text = post.write(ex.records, dialect, allow_unknown_payload=True)
        back = post.joint_targets(text, dialect)
        assert len(back) == len(rec_q), dialect
        tol = 1e-6 if dialect == "urscript" else (1e-12 if dialect == "cl" else math.radians(1e-4))
        assert np.max(np.abs(np.asarray(back) - np.asarray(rec_q))) < tol, dialect
    assert any("sand" in m.lower() and "planned" in m.lower() for m in ex.messages)


def test_ur_movep_poses_match_the_verified_joints_and_blends_stay_apart(part, tools):
    import re
    st = program.Station(robot="ur10e", work_xyz=[0.55, 0.15, 0.05], stock=cam.stock_box(part[0], 3.0))
    robot = program.load_robot("ur10e")
    ex = program.expand(st, robot, raster_program(), tools, part)
    opts = program.post_options("ur10e", "urscript")
    text = post.write(ex.records, "urscript", **opts)
    rec_q = [r.data["q"] for r in ex.records if r.kind in ("movej", "movel")]
    back = post.joint_targets(text, "urscript")
    assert len(back) == len(rec_q) and np.max(np.abs(np.asarray(back) - np.asarray(rec_q))) < 1e-6
    lines = [l for l in text.splitlines() if l.strip().startswith("movep(")]
    assert len(lines) > 100
    tcp = [np.asarray(r.data["tcp"]) for r in ex.records if r.kind == "tool"][-1]
    robot.tcp_offset = tcp
    B = opts["base_frame"]
    for line in lines[::40]:
        p = [float(v) for v in re.search(r"movep\(p\[([^\]]*)\]", line).group(1).split(",")]
        q = [float(v) for v in re.search(r"# q \[([^\]]*)\]", line).group(1).split(",")]
        T = np.linalg.inv(B) @ robot.tcp(q)   # FK in the controller base frame
        assert np.allclose(T[:3, 3], p[:3], atol=2e-6)
        assert np.allclose(post.rotvec(T[:3, :3]), p[3:], atol=2e-6) or \
            abs(np.linalg.norm(p[3:]) - math.pi) < 1e-3   # rotation vectors near pi may flip sign
    # blends: never more than 40% of the shorter neighbouring segment
    radii = post.blend_radii(ex.records, opts["blend_mm"] / 1000.0)      # blend_radii works in metres
    moves = [k for k, r in enumerate(ex.records) if r.kind in ("movej", "movel")]
    for a, k, b in zip(moves, moves[1:], moves[2:]):
        if radii[k] > 0:
            P = [np.asarray(ex.records[i].data["pose"])[:3, 3] for i in (a, k, b)]
            assert radii[k] <= 0.4 * min(np.linalg.norm(P[1] - P[0]), np.linalg.norm(P[2] - P[1])) + 1e-12


def test_cl_round_trip_and_tool_frames():
    T = np.eye(4)
    T[:3, :3] = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]])
    T[:3, 3] = [0.01, -0.02, 0.15]
    recs = [post.Rec("start", {"name": "t"}), post.Rec("tool", {"id": "B10", "tcp": T.tolist()}),
            post.Rec("movej", {"q": [0.1, -1.2, 1.3, -0.4, 0.5, 0.6]}), post.Rec("end")]
    back = post.parse_cl(post.write(recs, "cl"))
    assert [r.kind for r in back] == [r.kind for r in recs]
    ur = post.write(recs, "urscript")
    assert "set_tcp(p[0.010000, -0.020000, 0.150000, 0.000000, 0.000000, 1.570796])" in ur
    krl = post.write(recs, "krl", allow_unknown_payload=True)
    assert "$TOOL = {X 10.000, Y -20.000, Z 150.000, A 90.0000, B -0.0000, C 0.0000}" in krl or \
        "$TOOL = {X 10.000, Y -20.000, Z 150.000, A 90.0000, B 0.0000, C 0.0000}" in krl
    rapid = post.write(recs, "rapid", allow_unknown_payload=True)
    w, x, y, z = post.quat(T[:3, :3])
    assert abs(w - math.cos(math.pi / 4)) < 1e-12 and abs(z - math.sin(math.pi / 4)) < 1e-12
    assert "PERS tooldata t_B10" in rapid


def test_rough_plane_stays_above_the_part_and_inside_the_stock(part, tools):
    tris, mesh = part
    stock = cam.stock_box(tris, 3.0)
    tool = tools["W2"]   # flat spiral up-cut
    moves = cam.rough_plane(tris, mesh, tool, stock, stepdown=4.0, stepover=3.0, allowance=0.5)
    feed = np.array([p for k, p in moves if k == "feed"])
    assert len(feed) > 0
    assert feed[:, 2].max() < stock["zmax"]
    # no feed point gouges: the tip is at or above the drop-cutter height plus the allowance
    c = lc.cutter_of(tool)
    for p in feed[::7]:
        h = lc.drop_cutter(c, mesh, float(p[0]), float(p[1]))
        assert p[2] >= h + 0.5 - 1e-9 or not math.isfinite(h)


def test_spindle_stack_sets_the_tcp_and_checks_the_collet(part, tools):
    from lithocam.studio import spindles
    st = program.Station(robot="ur10e", work_xyz=[0.55, 0.15, 0.05], stock=cam.stock_box(part[0], 3.0))
    sp = st.spindle_model()
    assert sp.id == "cm_pds" and sp.collet == "ER20" and sp.max_collet_mm == 13.0
    t = tools["W7"]
    T = st.tool_tcp(t)
    assert abs(T[2, 3] * 1000 - (sp.gauge() + spindles.stickout(t))) < 1e-9
    # the cutter parts end exactly at the tip (collet face + stickout)
    parts = spindles.cutter_parts(t, spindles.stickout(t))
    assert abs(parts[-1][2] + parts[-1][3] - spindles.stickout(t)) < 1e-9
    # a 20 mm shank does not fit the CM-PDS ER20 collet (13 mm max): the expansion says so
    prog = program.Program("big", [program.Step("set_tool", {"tool": "S14"})])
    ex = program.expand(st, program.load_robot("ur10e"), prog, tools, part)
    assert any("exceeds the ER20 collet" in m for m in ex.messages), ex.messages
    rec = [r for r in ex.records if r.kind == "tool"][0]
    assert np.allclose(np.asarray(rec.data["tcp"]), st.tool_tcp(tools["S14"]))
    # the robot's TCP during machining is the cutter tip of that stack
    st2 = program.Station(robot="ur10e", work_xyz=[0.55, 0.15, 0.05], stock=cam.stock_box(part[0], 3.0),
                          spindle=spindles.to_dict(spindles.PRESETS["ur10e_example"]))
    assert program.Station.from_json(st2.to_json()).spindle_model() == st2.spindle_model()


def test_feed_gate_and_feed_reaches_every_cut(part, tools):
    """A cut with no feed is an error (never the writer's default speed); a set feed reaches every cutting move."""
    import re
    from lithocam import cutting_data
    st = program.Station(robot="ur10e", work_xyz=[0.55, 0.15, 0.05], stock=cam.stock_box(part[0], 3.0),
                         material="unobtainium")
    robot = program.load_robot("ur10e")
    tool = tools["W7"]
    if float(getattr(tool, "feed", 0) or 0) <= 0 and cutting_data.lookup("unobtainium", "flat") == []:
        prog = program.Program("NoFeed", [program.Step("raster", {"tool": "W7", "stepover": 12.0})])
        ex = program.expand(st, robot, prog, tools, part)
        assert ex.errors and "no feed" in ex.errors[0]
    prog = program.Program("Feed", [program.Step("raster", {"tool": "W7", "stepover": 12.0, "feed": 600.0})])
    ex = program.expand(st, robot, prog, tools, part)
    assert not ex.errors
    text = post.write(ex.records, "urscript", **program.post_options("ur10e", "urscript"))
    cuts = [l for l in text.splitlines() if l.strip().startswith("movep(")]
    assert cuts and all(re.search(r"v=0\.0(100|050),", l) for l in cuts)    # feed, or plunge at half the feed
    assert sum(1 for l in cuts if "v=0.0100," in l) > 10 * sum(1 for l in cuts if "v=0.0050," in l)


def test_linear_moves_post_as_linear_with_step_speed_and_blend(part, tools):
    st = program.Station(robot="kr120", work_xyz=[1.6, 0.0, 0.3], stock=cam.stock_box(part[0], 3.0))
    robot = program.load_robot("kr120")
    q0 = np.asarray(program.HOME["kr120"])
    T = robot.tcp(q0)
    T2 = T.copy()
    T2[:3, 3] += [0.0, 0.05, -0.05]
    prog = program.Program("Lin", [program.Step("movej", {"joints": list(np.degrees(q0)), "speed": 5.0}),
                                   program.Step("movel", {"pose": T2.tolist(), "speed": 7.0, "blend": 3.0}),
                                   program.Step("raster", {"tool": "W7", "stepover": 12.0, "feed": 600.0})])
    ex = program.expand(st, robot, prog, tools, part)
    krl = post.write(ex.records, "krl")
    assert "$VEL_AXIS[1] = 5" in krl
    assert "$VEL.CP = 0.0070" in krl and "$VEL.CP = 0.0100" in krl
    assert krl.count("LIN {X") > 10 and "PTP {AXIS" in krl
    rapid = post.write(ex.records, "rapid")
    assert rapid.count("MoveL [[") > 10 and "ConfL \\Off;" in rapid and "[7.000, 500" in rapid
    ur = post.write(ex.records, "urscript")
    assert "v=0.0070, r=0.0030" in ur
    # the LIN targets are the forward kinematics of the verified joints
    import re
    lins = list(re.finditer(r"LIN \{X ([^,]*), Y ([^,]*), Z ([^,]*),[^}]*\}[^;]*; q \[([^\]]*)\]", krl))
    for m in lins[1:][::30]:          # lins[0] is the taught move, made before the cutter was mounted
        q = [float(v) for v in m.group(4).split(",")]
        robot.tcp_offset = np.asarray([r.data["tcp"] for r in ex.records if r.kind == "tool"][-1])
        assert np.allclose(robot.tcp(q)[:3, 3] * 1000, [float(m.group(k)) for k in (1, 2, 3)], atol=2e-3)
    for dialect in ("urscript", "krl", "rapid"):
        back = post.joint_targets(post.write(ex.records, dialect), dialect)
        rec_q = [r.data["q"] for r in ex.records if r.kind in ("movej", "movel")]
        assert len(back) == len(rec_q) and np.max(np.abs(np.asarray(back) - np.asarray(rec_q))) < 1e-5


def test_transitions_are_simulated_motions(part, tools):
    st = program.Station(robot="ur10e", work_xyz=[0.55, 0.15, 0.05], stock=cam.stock_box(part[0], 3.0))
    ex = program.expand(st, program.load_robot("ur10e"), raster_program(), tools, part)
    q = ex.joints()
    assert np.max(np.abs(np.diff(q, axis=0))) <= math.radians(2) + 1e-6 or \
        any(s.label.startswith("transition") for s in ex.segments)
    steps = []
    for s in ex.segments:
        if s.label.startswith("transition"):
            steps.append(np.max(np.abs(np.diff(s.q, axis=0))) if len(s.q) > 1 else 0.0)
    assert all(v <= math.radians(2) + 1e-9 for v in steps)
    # no jump between consecutive segments larger than 2 deg
    ends = [(a.q[-1], b.q[0]) for a, b in zip(ex.segments, ex.segments[1:]) if len(a.q) and len(b.q)]
    assert all(np.max(np.abs(y - x)) <= math.radians(2) + 1e-6 for x, y in ends)


def test_surfacing5_ball_centre_on_offset_surface_and_lead(part, tools):
    """5-axis ball finishing: the ball centre (tip + R*axis) lies on the drop-cutter offset surface whatever the
    axis; the axis leans from the surface normal by the lead angle (until the tilt clamp); the robot follows it."""
    tris, mesh = part
    st = program.Station(robot="ur10e", work_xyz=[0.55, 0.15, 0.05], stock=cam.stock_box(tris, 3.0))
    ball = [t for t in tools.values() if t.kind == lc.ToolKind.BallEndMill and 4 <= t.diameter <= 12][0]
    moves = cam.surfacing5(tris, mesh, ball, st.stock, stepover=6.0, lead=15.0, max_tilt=45.0, smooth=1)
    feed = [m for m in moves if m[0] == "feed"]
    assert len(feed) > 50
    R = ball.diameter / 2
    c = lc.cutter_of(ball)
    leads = []
    for _, tip, a in feed[::7]:
        centre = tip + R * a
        h = lc.drop_cutter(c, mesh, float(centre[0]), float(centre[1]))
        if not math.isfinite(h):
            continue                                                 # beyond the part: no contact
        assert abs(centre[2] - (h + R)) < 1e-6                      # on the offset surface: no gouge
        assert math.degrees(math.acos(min(1.0, a[2]))) <= 45.0 + 1e-6
    prog = program.Program("F5", [program.Step("raster", {"tool": ball.id, "stepover": 20.0, "feed": 600.0}),
                                  program.Step("surfacing5", {"tool": ball.id, "stepover": 6.0, "feed": 600.0,
                                                              "spins": 8})])
    robot = program.load_robot("ur10e")
    ex = program.expand(st, robot, prog, tools, part)
    seg = [s for s in ex.segments if s.label.startswith("5-axis") or "5-axis" in s.label][-1]
    assert seg.ok.mean() > 0.95, ex.messages
    # the robot TCP z axis is minus the tool axis at every solved feed point
    recs = [r for r in ex.records if r.kind == "movel" and r.data.get("cut")]
    robot.tcp_offset = np.asarray([r.data["tcp"] for r in ex.records if r.kind == "tool"][-1])
    for r in recs[-200::23]:
        T = robot.tcp(r.data["q"])
        P = np.asarray(r.data["pose"])
        assert np.linalg.norm(T[:3, 3] - P[:3, 3]) < 1e-5
        assert P[:3, 2] @ T[:3, 2] > 1 - 1e-6
    for dialect in ("urscript", "krl", "rapid"):
        back = post.joint_targets("".join(post.write_files(ex.records, dialect, allow_unknown_payload=True)),
                                  dialect)   # KRL and RAPID split above max_lines: read back across the files
        assert len(back) == len([r for r in ex.records if r.kind in ("movej", "movel")])


def test_posted_path_within_tolerance_and_links_are_straight(part, tools):
    """Every CL point the simplification drops lies within the step tolerance of the posted path; links and
    retracts post as straight moves, and each pass starts with a plunge from just above the stone."""
    tris, mesh = part
    stock = cam.stock_box(tris, 3.0)
    moves = cam.raster(tris, mesh, tools["W7"], stock, stepover=6.0, tolerance=0.01)
    kept = cam.simplify(moves, 0.01)
    assert len(kept) < len(moves)
    feed_runs, cur = [], []
    for m in kept:
        if m[0] in ("feed", "plunge"):
            cur.append(np.asarray(m[1]))
        elif cur:
            feed_runs.append(np.array(cur))
            cur = []
    polyline = [r for r in feed_runs if len(r) > 1]
    for k, m in enumerate(moves):
        if m[0] != "feed":
            continue
        p = np.asarray(m[1])
        best = min(float(np.min([np.linalg.norm(np.cross(b - a, a - p)) / max(np.linalg.norm(b - a), 1e-12)
                                 if 0 <= (p - a) @ (b - a) <= (b - a) @ (b - a) else
                                 min(np.linalg.norm(p - a), np.linalg.norm(p - b))
                                 for a, b in zip(r[:-1], r[1:])])) for r in polyline)
        assert best <= 0.01 + 1e-6
        if k > 400:
            break
    kinds = [m[0] for m in moves]
    assert kinds.count("plunge") == sum(1 for a, b in zip(kinds, kinds[1:]) if b == "plunge")
    for a, b in zip(moves, moves[1:]):
        if b[0] == "plunge":
            assert a[0] == "rapid" and abs(a[1][2] - b[1][2] - cam.ENTRY_HEIGHT) < 1e-9 or a[1][2] - b[1][2] < 1e-9
    st = program.Station(robot="ur10e", work_xyz=[0.55, 0.15, 0.05], stock=stock)
    prog = program.Program("P", [program.Step("raster", {"tool": "W7", "stepover": 6.0, "feed": 600.0,
                                                         "tolerance": 0.01})])
    ex = program.expand(st, program.load_robot("ur10e"), prog, tools, part)
    recs = [r for r in ex.records if r.kind in ("movej", "movel")]
    assert recs[0].kind == "movej" and all(r.kind == "movel" for r in recs[1:])
    assert sum(1 for r in recs if r.data.get("cut")) == len([m for m in kept if m[0] in ("feed", "plunge")])


def test_station_json_round_trip():
    st = program.Station(stock={"xmin": 0, "xmax": 1, "ymin": 0, "ymax": 1, "zmin": 0, "zmax": 1},
                         programs=[raster_program()])
    back = program.Station.from_json(st.to_json())
    assert back.to_json() == st.to_json()


def test_links_below_the_stock_are_an_error():
    """A non-cutting sample with the TCP under the stock bottom (into the table) is an error; a cut there is not."""
    st = program.Station(robot="kr120")
    st.stock = {"xmin": 0, "xmax": 100, "ymin": 0, "ymax": 100, "zmin": 0, "zmax": 30}
    W = st.work_frame()

    def seg(z_mm, feed):
        p = W[:3, :3] @ np.array([0.05, 0.05, z_mm / 1000.0]) + W[:3, 3]
        return program.Segment(step=0, label="link", q=np.zeros((1, 6)), feed=np.array([feed]),
                               ok=np.array([True]), tcp=p.reshape(1, 3))
    assert program._links_below_stock(st, [seg(10.0, False), seg(-50.0, True)]) == ""
    msg = program._links_below_stock(st, [seg(10.0, False), seg(-50.0, False)])
    assert "below the bottom of the stock" in msg and "-50" in msg


def test_disc_saw_links_stay_above_the_slab():
    """Disc saw links are Cartesian: up, across with the blade turning, down. On the KR120 example no link takes
    the blade centre under the slab top plus the blade radius minus the deepest cut, and the expansion has no error."""
    from pathlib import Path
    from lithocam.studio import api
    stn = Path(__file__).resolve().parents[2] / "examples" / "studio" / "disc_saw_kr120.lcs.json"
    s = api.Session.open(stn)
    r = s.simulate(s.station.programs[0].name)
    assert r.ok and not r.errors, r.errors
    Wi = np.linalg.inv(s.station.work_frame())
    for sg in r.expansion.segments:
        if sg.label.startswith("Disc"):
            z = (Wi[2, :3] @ sg.tcp.T + Wi[2, 3]) * 1000.0
            f = np.asarray(sg.feed, bool)
            assert z[~f].min() >= z[f].min() - 1.0          # no link goes lower than the deepest cut
            # joint moves, each counted once (a joint move over the link travel posts as pieces on its own path,
            # studio.link_limits, every piece marked "split")
            links = [rr for k_, rr in enumerate(r.expansion.records) if rr.kind == "movej" and not (
                rr.data.get("split") and k_ + 1 < len(r.expansion.records) and
                r.expansion.records[k_ + 1].kind == "movej" and r.expansion.records[k_ + 1].data.get("split"))]
            assert len(links) <= 3                          # links post as linear moves, not joint moves
    assert r.unreachable == 0
    # linear moves never change arm configuration. Links post as their corners (one straight move per leg, not
    # their check samples), so a posted link move may turn the wrist a long way; the motion itself is the
    # simulated samples between the posted points, and those never jump
    for sg in r.expansion.segments:
        if sg.label.startswith("Disc"):
            step = float(np.degrees(np.abs(np.diff(np.asarray(sg.q), axis=0)).max()))
            assert step < 20.0, step
    mv = [rr for rr in r.expansion.records if rr.kind in ("movej", "movel")]
    jump = max(float(np.degrees(np.abs(np.asarray(b.data["q"]) - np.asarray(a.data["q"])).max()))
               for a, b in zip(mv, mv[1:]) if a.data.get("cut") and b.data.get("cut"))
    assert jump < 20.0, jump                                  # nor do consecutive posted cut samples


def test_spin_tracks_stay_continuous_through_an_axis_turn():
    """tool_pose measures spin from the work x axis projected across the tool axis; a horizontal tool axis turning
    through x flips that reference by 180 degrees. The spin tracks keep the tool x axis continuous instead."""
    W = np.eye(4)
    angs = np.radians(np.linspace(-60.0, 60.0, 61))           # axis turns through +x in the horizontal plane
    moves = [("rapid", [0.0, 0.0, 100.0], [math.cos(a), math.sin(a), 0.0]) for a in angs]
    spins = [2 * math.pi * k / 8 for k in range(8)]
    tr = program._spin_tracks(W, moves, spins)
    for k in range(8):
        xs = [program.tool_pose(W, m[1], m[2], tr[j][k])[:3, 0] for j, m in enumerate(moves)]
        steps = [math.degrees(math.acos(min(1.0, float(a @ b)))) for a, b in zip(xs, xs[1:])]
        assert max(steps) < 3.0, (k, max(steps))
    raw = [program.tool_pose(W, m[1], m[2], 0.0)[:3, 0] for m in moves]
    assert max(math.degrees(math.acos(min(1.0, float(a @ b)))) for a, b in zip(raw, raw[1:])) > 90.0


def test_centre_winds_moves_ur_wrists_to_the_middle_of_their_range():
    """A UR wrist at -249 degrees is the same pose as +111 degrees, which leaves more travel either way."""
    r = program.load_robot("ur10e")
    q = np.radians([10.0, -80.0, 100.0, -90.0, -249.0, 0.0])
    q2 = program._centre_winds(r, q)
    assert np.allclose(np.degrees(q2[4]), 111.0)
    assert np.allclose(r.tcp(q), r.tcp(q2), atol=1e-9)
