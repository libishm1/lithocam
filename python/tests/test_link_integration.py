# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""lithocam.linkplan, lithocam.ratecheck and the posted approximation inside the studio expansion
(outputs/2026-11-14/link_planning/INTEGRATION.md, pilz_fixes/INTEGRATION.md): failing links are planned (never
posted when refused), the wire guard checks the wire and the bow, a fixed table's index is checked against the arm's
waiting pose, slowed moves are reported, linear moves along cuts post with C_DIS / zones / blend radii from the
station's path tolerance, and the URDF loader refuses a joint cycle."""
import math

import pytest

np = pytest.importorskip("numpy")
from lithocam import post  # noqa: E402
from lithocam.studio import program  # noqa: E402
from needs_core import needs_core  # noqa: E402

# a KR120 wrist turn (axis 4 from -90 to +90 deg with axis 5 at 60 deg) with a 450 mm tool: both ends 269 mm over the
# stock bottom, the joint move between them swings the TCP to 229 mm under it
QA = [0.0, -60.0, 90.0, -90.0, 60.0, 0.0]
QB = [0.0, -60.0, 90.0, 90.0, 60.0, 0.0]


def _dip_station(**kw):
    st = program.Station(robot="kr120", work_xyz=[1.1, -0.3, 0.7], tool_length=450.0, **kw)
    st.stock = {"xmin": 0, "xmax": 600, "ymin": 0, "ymax": 600, "zmin": 0, "zmax": 63}
    return st


def _dip_program():
    return program.Program("P", [program.Step("movej", {"joints": QA}), program.Step("movej", {"joints": QB})])


def _robot(st):
    r = program.load_robot("kr120")
    r.tcp_offset = np.eye(4)
    r.tcp_offset[2, 3] = st.tool_length / 1000.0
    return r


@needs_core
def test_a_joint_move_under_the_stock_is_replanned_and_reads_back():
    st = _dip_station(link_planning={"enabled": False})
    ex = program.expand(st, _robot(st), _dip_program(), {}, q0=np.radians(QA))
    assert any("below the bottom of the stock" in e for e in ex.errors), ex.errors
    st = _dip_station()
    ex = program.expand(st, _robot(st), _dip_program(), {}, q0=np.radians(QA))
    assert not ex.errors, ex.errors
    assert any(r.kind == "comment" and r.data["text"].startswith("link replanned: tier") for r in ex.records)
    assert any("link replanned" in m for m in ex.messages)
    text = post.write(ex.records, "krl")
    back = np.asarray(post.joint_targets(text, "krl"))
    assert len(back) >= 2 and np.allclose(back[-1], np.radians(QB), atol=1e-6)
    moves = [r for r in ex.records if r.kind in ("movej", "movel")]
    assert all(np.allclose(np.asarray(b), np.asarray(m.data["q"]), atol=1e-6) for b, m in zip(back, moves))
    # every simulated sample of the planned motion stays over the floor
    Wi = np.linalg.inv(st.work_frame())
    r = _robot(st)
    T = r.tcp_many(ex.joints())
    assert ((T[:, :3, 3] @ Wi[2, :3] + Wi[2, 3]) * 1000.0).min() >= -program.BELOW_STOCK_MM - 1e-6


@needs_core
def test_a_refused_link_is_an_error_and_is_not_posted():
    st = _dip_station(link_planning={"tiers": [1]})                  # the direct move only: it goes under the stock
    ex = program.expand(st, _robot(st), _dip_program(), {}, q0=np.radians(QA))
    assert any("link refused (not posted)" in e for e in ex.errors), ex.errors
    assert not any(r.kind == "comment" and r.data["text"].startswith("link replanned") for r in ex.records)


def test_station_key_follows_the_link_settings():
    a, b = _dip_station(), _dip_station(link_planning={"seed": 3})
    assert program.station_key(a, _dip_program()) != program.station_key(b, _dip_program())
    assert program.link_settings(b)["seed"] == 3 and program.link_settings(a)["engine"] == "rrtc"


# ---------------------------------------------------------------- fixed-table index: the arm's waiting pose
class _TableFake:
    """A backend whose part touches the arm only at the held configuration HOLD while the table is between 100 and
    200 deg (no Tesseract): enough to see where the expansion lets the arm wait."""
    name = "fake table"
    checks_collision = True

    def __init__(self, hold):
        self.hold = np.asarray(hold, float)
        self.e = 0.0
        self.turns = []

    def place_part(self, work, yaw):
        self.e = float(yaw)
        self.turns.append(math.degrees(self.e))

    def in_collision(self, q, e1=None):
        return bool(np.allclose(q, self.hold, atol=1e-9) and 100.0 <= math.degrees(self.e) <= 200.0)

    def in_collision_swept(self, qa, qb, ea=None, eb=None):
        # the contact is the one configuration HOLD: a motion meets it only where it starts or ends there (a backend
        # without a continuous check is refused since 2026-12-06: linkplan fails closed)
        return self.in_collision(qa) or self.in_collision(qb)


def _table_station(**kw):
    st = program.Station(robot="kr120", work_xyz=[1.4, 0.0, 0.3], tool_length=300.0,
                         turntable={"diameter": 0.8, "height": 0.04, "driven": "operator"}, **kw)
    st.stock = {"xmin": -200, "xmax": 200, "ymin": -200, "ymax": 200, "zmin": 0, "zmax": 300}
    return st


HOLD = [0.0, -80.0, 100.0, 0.0, 70.0, 0.0]
NEXT = [10.0, -80.0, 100.0, 0.0, 70.0, 0.0]


def _table_program():
    return program.Program("T", [program.Step("movej", {"joints": HOLD}), program.Step("setup", {"yaw": 180.0}),
                                 program.Step("movej", {"joints": NEXT})])


@needs_core
def test_the_waiting_pose_touching_the_turning_part_is_refused_without_link_planning():
    st = _table_station(link_planning={"enabled": False})
    be = _TableFake(np.radians(HOLD))
    ex = program.expand(st, _robot(st), _table_program(), {}, q0=np.radians(HOLD), backend=be)
    assert any("waits at its last position while the table turns" in e and "180" in e for e in ex.errors), ex.errors


@needs_core
def test_the_arm_lifts_or_parks_before_the_table_turns():
    st = _table_station()
    be = _TableFake(np.radians(HOLD))
    ex = program.expand(st, _robot(st), _table_program(), {}, q0=np.radians(HOLD), backend=be)
    assert not ex.errors, ex.errors
    kinds = [r.kind for r in ex.records]
    k_tab = kinds.index("table")
    # the arm leaves HOLD before the table record: a move between the first movej and the table
    first = next(k for k, r in enumerate(ex.records) if r.kind in ("movej", "movel"))
    assert any(r.kind in ("movej", "movel") for r in ex.records[first + 1:k_tab])
    assert any("waits" in m for m in ex.messages), ex.messages
    # direct tier only: no lift, so the arm parks (home) while the table turns
    st = _table_station(link_planning={"tiers": [1]})
    ex = program.expand(st, _robot(st), _table_program(), {}, q0=np.radians(HOLD), backend=_TableFake(np.radians(HOLD)))
    assert not ex.errors, ex.errors
    park = [r for r in ex.records[:[r.kind for r in ex.records].index("table")] if r.kind == "movej"]
    assert np.allclose(park[-1].data["q"], program.HOME["kr120"])
    assert any("waits at" in m and "touches the part" in m for m in ex.messages)


# ---------------------------------------------------------------- wire steps: the guard checks the wire and the bow
def test_the_wire_guard_checks_the_wire_ends_and_the_bow():
    G = program.wire_guard_points("kr120")
    assert G.shape[1] == 3 and np.allclose(G[0], 0) and len(G) > 3
    assert np.allclose(G[1], [-0.40, 0.0, 0.60]) and np.allclose(G[2], [0.40, 0.0, 0.60])     # the wire's ends
    r = program.load_robot("kr120")
    r.tcp_offset = np.eye(4)
    st = program.Station(robot="kr120", work_xyz=[1.1, -0.3, 0.7])
    q = np.radians([0.0, -90.0, 90.0, 0.0, 90.0, 0.0])        # tool0 z level: the bow reaches 600 mm sideways
    Wi = np.linalg.inv(st.work_frame())
    z0 = float(program._heights_mm(r, q[None], Wi)[0])           # the flange
    zg = float(program._heights_mm(r, q[None], Wi, G)[0])        # the lowest wire or bow point
    assert zg < z0 - 30.0
    st.stock = {"xmin": 0, "xmax": 600, "ymin": 0, "ymax": 600, "zmin": (z0 + zg) / 2 + program.BELOW_STOCK_MM,
                "zmax": z0 + 400}
    T = r.tcp_many(q[None])[:, :3, 3]
    flange = program.Segment(0, "link", q[None], np.zeros(1, bool), np.ones(1, bool), T)
    wire = program.Segment(0, "link", q[None], np.zeros(1, bool), np.ones(1, bool), T, guard=G)
    assert program._links_below_stock(st, [flange], r) == ""          # the flange alone is over the floor
    msg = program._links_below_stock(st, [wire], r)
    assert "the wire or the bow below the bottom of the stock" in msg


# ---------------------------------------------------------------- rate check in the expansion
@needs_core
def test_a_wrist_line_at_100_mm_s_is_slowed_and_reported():
    """The Pilz wrist test as studio linear moves (UR10e, through q5 = 0 at 100 mm/s): the rate check lowers "v" on
    the moves near the singularity and says so; the joints are unchanged."""
    from lithocam.studio.kinematics import load_urdf
    rb = load_urdf(program.CELLS / "ur10e.urdf")
    qa = np.array([0.0, -1.2, 1.5, -1.87, 0.10, 0.0])
    qb = np.array([0.35, -1.2, 1.5, -1.87, -0.10, 0.0])
    Ta, Tb = rb.tcp(qa), rb.tcp(qb)
    n = int(math.ceil(np.linalg.norm(Tb[:3, 3] - Ta[:3, 3]) * 1000.0 / 5.0))      # the straight line every 5 mm
    steps = [program.Step("movej", {"joints": np.degrees(qa).tolist()})]
    for t in np.linspace(0, 1, n + 1)[1:]:
        steps.append(program.Step("movel", {"pose": program.interp_pose(Ta, Tb, t).tolist(), "speed": 100.0,
                                                "blend": 0.5}))
    st = program.Station(robot="ur10e", path_tolerance_mm=0.0)
    ex = program.expand(st, program.load_robot("ur10e"), program.Program("W", steps), {}, q0=qa)
    assert any(m.startswith("rate check:") and "example" in m for m in ex.messages), ex.messages
    v = [r.data["v"] for r in ex.records if r.kind == "movel"]
    assert min(v) < 100.0 and max(v) == pytest.approx(100.0)


# ---------------------------------------------------------------- approximate positioning from the path tolerance
def _cut_records(tol):
    recs = [post.Rec("start", {"name": "p"}), post.Rec("movej", {"q": [0.0] * 6})]
    pose = lambda x, z: [[1, 0, 0, x], [0, 1, 0, 0], [0, 0, 1, z], [0, 0, 0, 1]]  # noqa: E731
    recs.append(post.Rec("movel", {"q": [0.0] * 6, "pose": pose(0.0, 0.1), "v": 50.0}))
    recs.append(post.Rec("movel", {"q": [0.0] * 6, "pose": pose(0.0, 0.0), "v": 5.0, "cut": True, "plunge": True}))
    for k, x in enumerate((0.01, 0.02, 0.0205, 0.03)):
        recs.append(post.Rec("movel", {"q": [0.0] * 6, "pose": pose(x, 0.0), "v": 10.0, "cut": True}))
        if k == 1:
            recs.append(post.Rec("comment", {"text": "pass"}))
    recs.append(post.Rec("io_set", {"port": 1, "value": True}))
    recs.append(post.Rec("movel", {"q": [0.0] * 6, "pose": pose(0.03, 0.1), "v": 50.0}))
    recs.append(post.Rec("end"))
    return post.approximate(recs, tol)


def test_moves_along_cuts_approximate_and_process_points_stop_exactly():
    recs = _cut_records(0.5)
    r = [x.data.get("r") for x in recs if x.kind == "movel"]
    # approach (into the plunge) exact, plunge exact, cut corners 0.5 mm (40 % of a 0.5 mm move: 0.2 mm), a comment
    # does not stop, the move before an I/O stops, the last move stops
    assert r[0] == 0.0 and r[1] == 0.0
    assert r[2] == pytest.approx(0.0005) and r[3] == pytest.approx(0.0002) and r[4] == pytest.approx(0.0002)
    assert r[5] == 0.0 and r[6] == 0.0
    krl = post.write(recs, "krl")
    lins = [ln for ln in krl.splitlines() if ln.strip().startswith("LIN")]
    assert [("C_DIS" in ln) for ln in lins] == [False, False, True, True, True, False, False]
    assert "$APO.CDIS = 0.50" in krl and "$APO.CDIS = 0.20" in krl
    rapid = post.write(recs, "rapid")
    assert "VAR zonedata zlc_0p50 := [FALSE, 0.50" in rapid and rapid.count(", fine, ") >= 4
    ur = post.write(recs, "urscript")
    assert "r=0.0005" in ur and "r=0.0000" in ur
    for d in ("krl", "rapid", "urscript"):                    # the joint read-back still finds every move
        assert len(post.joint_targets(post.write(recs, d), d)) == 8
    assert all(x.data.get("r") is None for x in _cut_records(0.0) if x.kind == "movel")


# ---------------------------------------------------------------- URDF loader
def test_a_joint_cycle_is_refused_not_looped(tmp_path):
    from lithocam.studio.kinematics import load_urdf
    p = tmp_path / "cyc.urdf"
    p.write_text("<robot name='c'><link name='a'/><link name='b'/><link name='tool0'/>"
                 "<joint name='j1' type='revolute'><parent link='a'/><child link='b'/><axis xyz='0 0 1'/></joint>"
                 "<joint name='j2' type='revolute'><parent link='b'/><child link='a'/><axis xyz='0 0 1'/></joint>"
                 "<joint name='j3' type='fixed'><parent link='b'/><child link='tool0'/></joint></robot>",
                 encoding="utf-8")
    with pytest.raises(ValueError, match="joint cycle"):
        load_urdf(p)
    p.write_text("<robot name='d'><link name='a'/><link name='b'/><link name='c'/>"
                 "<joint name='j1' type='fixed'><parent link='a'/><child link='c'/></joint>"
                 "<joint name='j2' type='fixed'><parent link='b'/><child link='c'/></joint></robot>",
                 encoding="utf-8")
    with pytest.raises(ValueError, match="child of two joints"):
        load_urdf(p)
    assert load_urdf(program.CELLS / "kr120.urdf").dof == 6


# ---------------------------------------------------------------- relief part as collision geometry
robot_mod = pytest.importorskip("lithocam.robot", reason="tesseract-robotics not installed", exc_type=ImportError)


@needs_core
def test_a_relief_part_is_collision_geometry_and_scene_changes_are_skipped():
    from pathlib import Path
    from lithocam.studio import cam, planner
    st = program.Station.load(Path(program.CELLS).parent / "examples" / "studio" / "temple_relief_kr120.lcs.json")
    be = planner.make_backend(st, program.CELLS)
    assert "part" in be.cell.obstacles and be.has_part
    r = program.load_robot("kr120")
    r.tcp_offset = np.eye(4)
    r.tcp_offset[2, 3] = 0.50                                  # 50 mm past the spindle nose (it ends at 450 mm)
    H, meta = cam.load_heightfield(st.part_path)
    top = float(meta["base_mm"]) + float(H[255, 255])
    W = st.work_frame()
    q_over, ok1 = program.solve_start(r, program.down_pose(W, [300.0, 300.0, top + 30.0]), program.HOME["kr120"])
    q_in, ok2 = program.solve_start(r, program.down_pose(W, [300.0, 300.0, top - 80.0]), q_over)
    assert ok1 and ok2
    be.set_tool_mode("spindle")
    assert not be.in_collision(q_over) and be.in_collision(q_in)
    assert be.in_collision_swept(q_over, q_in)
    mgr = be.cell._mgr
    be.set_tool_mode("spindle")
    be.place_part(W, 0.0)
    assert be.cell._mgr is mgr                                 # no scene change: the contact managers stay
    pieces = planner.relief_collision_tiles(st.part_path)
    assert len(pieces) > 1000 and all(len(p) >= 8 and p[:, 2].min() == 0.0 for p in pieces)
