# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Clearance links (2026-11-17, statue_links item 3): retract along the tool axis to a cylinder about the table axis
outside everything on the table, travel on it, approach along the tool axis. Built, then accepted only through the
same verification as every tier; off by default (the tiers and the scene are unchanged)."""
import math

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("tesseract_robotics", reason="tesseract-robotics not installed")
from lithocam import linkplan  # noqa: E402
from lithocam.studio import program  # noqa: E402
from test_linkplan import W, _fin, _independent_check  # noqa: E402
from needs_core import needs_core  # noqa: E402

FIN_CORNERS = np.array([[[x, y, 0.0], [x, y, 350.0]] for x in (-250.0, 250.0) for y in (-20.0, 20.0)])   # its edges
FIN_TRIS = np.array([[[-250.0, -20.0, 0.0], [250.0, -20.0, 0.0], [250.0, 20.0, 350.0]]])


@needs_core
def test_clearance_link_goes_round_the_fin_on_the_shell_and_is_verified():
    robot, be, qa, qb, scene = _fin()
    scene.shell = linkplan.shell_envelope(FIN_CORNERS)
    res = linkplan.plan_link(robot, be, qa, qb, scene, options=linkplan.LinkOptions(tiers=(1, linkplan.TIER_CLEARANCE)))
    assert not res.attempts[0]["ok"]                              # the direct move sweeps through the fin
    assert res.ok and res.tier == linkplan.TIER_CLEARANCE and res.engine == "clearance", res.reason
    _independent_check(robot, be, res, scene)
    # every sample outside the fin's footprint radius (the shell is 50 mm outside it) or above its top
    T = robot.tcp_many(res.samples)
    P = (np.linalg.inv(W) @ np.c_[T[:, :3, 3], np.ones(len(T))].T).T[:, :3] * 1000.0
    assert (np.hypot(P[:, 0], P[:, 1]) > 250.8).all() or (P[:, 2] > 350.0).all()
    assert res.checks["clearance"]["radius_mm"] == pytest.approx(math.hypot(250.0, 20.0) + 50.0, abs=0.06)


def test_no_shell_or_a_shell_too_far_falls_back():
    robot, be, qa, qb, scene = _fin()
    res = linkplan.plan_link(robot, be, qa, qb, scene, options=linkplan.LinkOptions(tiers=(linkplan.TIER_CLEARANCE, 2)))
    assert res.ok and res.tier == 2 and res.attempts[0]["reason"] == "no shell"
    scene.shell = linkplan.shell_envelope(FIN_CORNERS * [4.0, 4.0, 1.0])      # a 1 m radius shell, the tool points up
    res = linkplan.plan_link(robot, be, qa, qb, scene, options=linkplan.LinkOptions(
        tiers=(linkplan.TIER_CLEARANCE, 2), max_retract_mm=100.0))
    assert res.ok and res.tier == 2 and "max_retract_mm" in res.attempts[0]["reason"]


def test_the_option_is_off_by_default_and_changes_nothing_then():
    st = program.Station(robot="ur10e")
    links = program._Links(st, program.load_robot("ur10e"), None, (FIN_TRIS, None), [], [], [], "e1")
    assert not program.link_settings(st)["clearance_links"] and not links.clearance_on()
    assert links.options().tiers == (1, 2, 3)
    st.link_planning = {"clearance_links": True}
    on = program._Links(st, program.load_robot("ur10e"), None, (FIN_TRIS, None), [], [], [], "e1")
    assert on.clearance_on() and on.options().tiers == (1, linkplan.TIER_CLEARANCE, 2, 3)
    sh = on.shell()                                                # the triangle covers every slab it spans
    assert sh.radius(100.0, 110.0) == pytest.approx(math.hypot(250.0, 20.0)) and sh.top == pytest.approx(350.0)
    assert program.TIER_CLEARANCE_ID == linkplan.TIER_CLEARANCE
    wire = program._Links(st, None, None, (FIN_TRIS, None), [], [], [], "e1")
    wire.guard = [[0.0, 0.0, 0.1]]                                 # a wire step: no clearance links
    assert not wire.clearance_on()


@needs_core
def test_with_the_option_off_the_tier_never_runs_and_the_expansion_is_the_same(tmp_path, monkeypatch):
    """A statue finishing step with the collision cell (E1 table, mushroom part): with clearance_links unset or false
    the clearance tier is never entered and the two expansions give the same records and samples; verify without
    `must` keeps the samples it always kept."""
    from lithocam.studio import planner
    from test_statue_studio import FIN, _station, cell as _cell_fixture  # noqa: F401
    from test_statue import mushroom
    from test_statue_studio import TOOLS_CSV, _write_stl
    from lithocam.studio import cam
    from lithocam.studio.core import lc
    V, F = mushroom()
    _write_stl(tmp_path / "part.stl", V, F)
    (tmp_path / "tools.csv").write_text(TOOLS_CSV)
    tools = {t.id: t for t in lc.read_tool_library(str(tmp_path / "tools.csv")).tools}
    tris = cam.load_stl(tmp_path / "part.stl")
    part = (tris, cam.trimesh(tris))

    def never(*a, **k):
        raise AssertionError("the clearance tier ran with the option off")
    monkeypatch.setattr(linkplan, "_tier_clearance", never)
    digests = []
    for lp in (None, {"clearance_links": False}):
        st = _station("irb6700", [2.0, 0.0, 0.9], {"diameter": 0.12, "height": 0.02, "driven": "e1",
                                                    "e1_limits_deg": [-400, 400], "e1_speed_deg_s": 30,
                                                    "e1_max_step_deg": 10}, tmp_path)
        st.link_planning = lp
        prog = program.Program("F", [program.Step("movej", {"joints": [0, 0, 0, 0, 30, 0]}),
                                     program.Step("setup", {"yaw": 0.0}),
                                     program.Step("statue_finish5", dict(FIN, table="e1"))])
        be = planner.make_backend(st, program.CELLS)
        ex = program.expand(st, program.load_robot("irb6700"), prog, tools, part, backend=be)
        q = np.concatenate([s.q for s in ex.segments if len(s.q)])
        ok = np.concatenate([s.ok for s in ex.segments if len(s.q)])
        digests.append((q.tobytes(), ok.tobytes(), [(r.kind, sorted(r.data.items(), key=lambda kv: kv[0]).__repr__())
                                                    for r in ex.records], list(ex.errors)))
    assert digests[0] == digests[1]
    # decimate with no `must` keeps what it kept before (the old rule, written out here)
    robot, be, qa, qb, scene = _fin()
    chk = linkplan._Checker(robot, be, scene, linkplan.LinkOptions())
    rng = np.random.default_rng(5)
    Q = np.cumsum(rng.normal(0, 0.01, (200, 6)), axis=0)
    E = np.zeros(200)
    keep, step = [0], chk.step
    for k in range(1, 200):
        if float(np.max(np.abs(Q[k] - Q[keep[-1]]))) > step + 1e-9 and k - 1 > keep[-1]:
            keep.append(k - 1)
    keep.append(199) if keep[-1] != 199 else None
    assert chk.decimate(Q, E) == keep
    assert set(range(0, 200, 7)) <= set(chk.decimate(Q, E, must=range(0, 200, 7)))


def test_shell_bins_hold_every_piece_in_its_sector():
    """The angular bins (2026-11-21): every point of every piece within an arc's sector (and the band's heights) is
    at most the sector's radius from the axis; a sector away from the pieces is smaller than the whole turn; a piece
    given as 'everywhere' (the turntable rim) counts in every bin."""
    rng = np.random.default_rng(3)
    c = rng.uniform(-400, 400, (300, 1, 3)) * [1.0, 1.0, 0.5] + [0.0, 0.0, 200.0]
    tris = c + rng.normal(0, 40, (300, 3, 3))
    sh = linkplan.shell_envelope(tris, nbins=36)
    for _ in range(200):
        a0, sw = rng.uniform(-np.pi, np.pi), rng.uniform(-2.0, 2.0)
        z0 = rng.uniform(0, 400)
        R = sh.radius(z0, z0 + 50.0, (a0, sw))
        w = rng.dirichlet([1, 1, 1], (300, 20))                            # points inside each triangle
        P = np.einsum("nkj,nji->nki", w, tris).reshape(-1, 3)
        ang = np.remainder(np.arctan2(P[:, 1], P[:, 0]) - min(a0, a0 + sw), 2 * np.pi)
        inside = (ang <= abs(sw)) & (P[:, 2] >= z0) & (P[:, 2] <= z0 + 50.0)
        assert (np.hypot(P[inside, 0], P[inside, 1]) <= R + 1e-9).all()
    one = linkplan.shell_envelope(np.array([[[300.0, 10.0, 0.0], [320.0, -10.0, 0.0], [310.0, 0.0, 100.0]]]))
    assert one.radius(0, 100) == pytest.approx(math.hypot(320.0, 10.0))
    assert one.radius(0, 100, (np.pi - 0.2, 0.4)) == 0.0                   # the far side: nothing there
    assert one.radius(0, 100, (-0.1, 0.2)) == pytest.approx(math.hypot(320.0, 10.0))
    rim = linkplan.shell_envelope(np.array([[[300.0, 10.0, 0.0], [320.0, -10.0, 0.0], [310.0, 0.0, 100.0]]]),
                                  everywhere=np.array([[[400.0, 0.0, 50.0]] * 3]))
    assert rim.radius(0, 100, (np.pi - 0.2, 0.4)) == pytest.approx(400.0)


@needs_core
def test_clearance_link_waypoints_are_thinned_only_where_verified():
    """The fin's clearance link posts fewer waypoints than it constructs; every posted joint move passes a fresh
    verification (the samples are the posted motion); with thinning off every constructed sample is posted."""
    robot, be, qa, qb, scene = _fin()
    scene.shell = linkplan.shell_envelope(FIN_CORNERS)
    thin = linkplan.plan_link(robot, be, qa, qb, scene, options=linkplan.LinkOptions(tiers=(linkplan.TIER_CLEARANCE,)))
    full = linkplan.plan_link(robot, be, qa, qb, scene, options=linkplan.LinkOptions(
        tiers=(linkplan.TIER_CLEARANCE,), clearance_thin_deg=0.0))
    assert thin.ok and full.ok, (thin.reason, full.reason)
    ct, cf = thin.checks["clearance"], full.checks["clearance"]
    assert cf["waypoints"] == cf["constructed"] == len(full.waypoints)
    assert ct["constructed"] == cf["constructed"] and len(thin.waypoints) == ct["waypoints"] < ct["constructed"] / 3
    for res in (thin, full):
        _independent_check(robot, be, res, scene)
        for a, b in zip(res.waypoints[:-1], res.waypoints[1:]):             # each posted move on its own
            chk = linkplan._Checker(robot, be, scene, linkplan.LinkOptions())
            Qd, Ed = chk.densify([a, b], [0.0, 0.0])
            assert chk.verify(Qd, Ed)["ok"]
    assert thin.motion_s <= full.motion_s + 1e-9
