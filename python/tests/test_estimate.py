# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Time and cost estimate (lithocam.estimate): the trapezoid of a joint move, blended vs stop-and-go linear runs,
events timed only with given durations, cost only from given rates, routes ranked, and the API on a real program."""
import math

import numpy as np
import pytest

from lithocam import estimate as EST
from lithocam.post import Rec


def _pose(x_mm, y_mm=0.0, z_mm=0.0):
    T = np.eye(4)
    T[:3, 3] = [x_mm / 1000, y_mm / 1000, z_mm / 1000]
    return T.tolist()


def test_90_degree_joint_move_is_the_trapezoid():
    recs = [Rec("movej", {"q": [0, 0, 0, 0, 0, 0]}), Rec("movej", {"q": [math.pi / 2, 0.3, 0, 0, 0, 0]})]
    e = EST.estimate(recs, limits=EST.Limits(joint_speed_max=1.0, joint_accel=1.0, movej_fraction=1.0))
    assert e.seconds == pytest.approx(math.pi / 2 + 1.0, rel=0.01)      # D / v + v / a on the leading joint
    short = [Rec("movej", {"q": [0] * 6}), Rec("movej", {"q": [0.25, 0, 0, 0, 0, 0]})]
    e2 = EST.estimate(short, limits=EST.Limits(joint_speed_max=1.0, joint_accel=1.0, movej_fraction=1.0))
    assert e2.seconds == pytest.approx(2 * math.sqrt(0.25), rel=1e-9)  # triangle


def test_linear_run_blended_and_stop_and_go():
    q = [0.0] * 6
    recs = [Rec("speed", {"linear": 50.0})] + [Rec("movel", {"q": q, "pose": _pose(10 * k), "cut": True})
                                               for k in range(11)]
    e = EST.estimate(recs, limits=EST.Limits(linear_accel=0.5))
    a = 500.0                                                          # mm/s2
    assert e.lengths["cut_mm"] == pytest.approx(100.0)
    assert e.seconds == pytest.approx(100 / 50 + 50 / a, rel=1e-9)     # one trapezoid over the run
    per = 2 * math.sqrt(10 / a) if 10 < 50 * 50 / a else 10 / 50 + 50 / a
    assert e.seconds_stop_go == pytest.approx(10 * per, rel=1e-9)
    assert e.seconds <= e.seconds_stop_go


def test_joint_and_table_limits_slow_a_linear_move():
    recs = [Rec("movel", {"q": [0] * 6, "pose": _pose(0), "e1": 0.0}),
            Rec("movel", {"q": [2.0, 0, 0, 0, 0, 0], "pose": _pose(1.0), "e1": 90.0, "v": 100.0})]
    e = EST.estimate(recs, limits=EST.Limits(joint_speed_max=1.0, e1_speed_deg_s=30.0))
    assert e.seconds >= 3.0 - 1e-9                                      # 90 deg at 30 deg/s
    e2 = EST.estimate(recs, limits=EST.Limits(joint_speed_max=1.0))
    assert e2.seconds == pytest.approx(2.0, rel=0.05)                   # 2 rad at 1 rad/s


def _corner_recs(v, r_m=None, cut=True, a_deg=90.0, leg=100.0):
    """Two legs of `leg` mm meeting at a corner that turns the path by a_deg."""
    c, s = math.cos(math.radians(a_deg)), math.sin(math.radians(a_deg))
    pts = [(0.0, 0.0), (leg, 0.0), (leg + leg * c, leg * s)]
    out = []
    for k, (x, y) in enumerate(pts):
        d = {"q": [0.0] * 6, "pose": _pose(x, y), "cut": cut, "v": v}
        if k == 1 and r_m is not None:
            d["r"] = r_m
        out.append(Rec("movel", d))
    return out


def test_corner_speed_closed_form():
    a = 500.0                                                          # mm/s2 (0.5 m/s2, the URScript default)
    assert EST.corner_speed(math.pi / 2, 0.5, a) == pytest.approx(math.sqrt(a * 0.5))     # ~15.8 mm/s at 0.5 mm
    assert EST.corner_speed(math.radians(60), 2.0, a) == pytest.approx(math.sqrt(a * 2.0 / math.tan(math.radians(30))))
    assert EST.corner_speed(1e-9, 0.0, a) == math.inf and EST.corner_speed(0.3, 0.0, a) == 0.0
    # joint limit at the corner: g turns from (0.01, 0) to (0, 0.01) rad/mm over the arc rho * theta
    vj = EST.corner_speed(math.pi / 2, 20.0, a, [0.01, 0.0], [0.0, 0.01], [3.0, 3.0])
    assert vj == pytest.approx(min(math.sqrt(a * 20.0), math.sqrt(3.0 * 20.0 * math.pi / 2 / 0.01)))


def test_a_blended_corner_slows_the_run_to_the_corner_speed():
    a, v, L = 500.0, 250.0, 100.0
    lim = EST.Limits(linear_accel=0.5, joint_speed_max=100.0)
    vc = math.sqrt(a * 0.5)
    vp = math.sqrt(a * L + vc * vc / 2)                                # each leg a triangle: 0 -> vp -> vc
    want = 2 * (2 * vp - vc) / a
    e = EST.estimate(_corner_recs(v, r_m=0.0005), limits=lim)
    assert e.seconds == pytest.approx(want, rel=1e-9)
    assert e.corners == {"limited": 1, "stops": 0, "min_mm_s": pytest.approx(vc, abs=1e-3)}
    # the old law (full speed through the corner) and the exact stop bracket it
    old = EST.estimate(_corner_recs(v, r_m=0.0005), limits=EST.Limits(linear_accel=0.5, joint_speed_max=100.0,
                                                                         corner_speed=False))
    stop = EST.estimate(_corner_recs(v), limits=lim)                  # no blend: exact stop
    assert old.seconds == pytest.approx(2 * math.sqrt(2 * L / a) * 1.0 if 2 * L < v * v / a else 2 * L / v + v / a)
    assert old.seconds < e.seconds < stop.seconds
    assert stop.seconds == pytest.approx(stop.seconds_stop_go, rel=1e-12) and stop.corners["stops"] == 1
    # a straight line has no corner: unchanged
    e2 = EST.estimate(_corner_recs(v, a_deg=0.0), limits=lim)
    assert e2.seconds == pytest.approx(2 * L / v + v / a if 2 * L >= v * v / a else 2 * math.sqrt(2 * L / a))


def test_link_blends_in_air():
    """Links get their own blend radius (an example value), capped at 40 % of the shorter move; cut corners keep
    theirs. A 20 mm link blend runs the corner at sqrt(a rho) instead of nearly stopping."""
    recs = _corner_recs(250.0, cut=False)
    e05 = EST.estimate(recs, limits=EST.Limits(blend_mm=0.5, joint_speed_max=100.0))
    e20 = EST.estimate(recs, limits=EST.Limits(blend_mm=0.5, link_blend_mm=EST.LINK_BLEND_EXAMPLE_MM,
                                               joint_speed_max=100.0))
    assert e20.corners["min_mm_s"] == pytest.approx(math.sqrt(500.0 * 20.0), abs=1e-3)
    assert e05.corners["min_mm_s"] == pytest.approx(math.sqrt(500.0 * 0.5), abs=1e-3) and e20.seconds < e05.seconds
    tagged = EST.assign_blends(recs + _corner_recs(250.0, cut=True, leg=10.0), cut_blend_mm=0.5, link_blend_mm=20.0)
    assert tagged[1].data["r"] == pytest.approx(0.020) and tagged[4].data["r"] == pytest.approx(0.0005)
    assert tagged[0].data.get("r") is None and "r" not in recs[1].data      # input records unchanged
    short = EST.assign_blends(_corner_recs(250.0, cut=False, leg=30.0), 0.5, 20.0)
    assert short[1].data["r"] == pytest.approx(0.4 * 0.030)                 # 40 % of the shorter move


def test_a_tool_turn_takes_time_with_an_orientation_limit():
    Rz = np.array([[0.0, -1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
    p1 = np.asarray(_pose(10.0))
    recs = [Rec("movel", {"q": [0.0] * 6, "pose": _pose(0.0), "v": 100.0}),
            Rec("movel", {"q": [0.0] * 6, "pose": _pose(10.0), "v": 100.0}),
            Rec("movel", {"q": [0.0] * 6, "pose": (p1 @ Rz).tolist(), "v": 100.0})]    # 90 deg turn on the spot
    lim = dict(linear_accel=0.5, joint_speed_max=100.0)
    e0 = EST.estimate(recs, limits=EST.Limits(**lim))
    assert e0.seconds == pytest.approx(EST._trap(10.0, 100.0, 500.0))         # the turn was 0 s
    vr = math.radians(90.0)
    e1 = EST.estimate(recs, limits=EST.Limits(rot_speed=vr, **lim))
    rho = 100.0 / vr
    assert e1.seconds == pytest.approx(EST._trap(10.0 + rho * math.pi / 2, 100.0, 500.0), rel=1e-9)
    from lithocam import timelaw
    assert e1.seconds >= timelaw.lin_time(0.0, math.pi / 2, 100.0, 500.0, vr)


def test_events_and_cost_only_from_given_values():
    recs = [Rec("tool_change", {"id": "B6"}), Rec("tool", {"id": "B6"}), Rec("pause", {"seconds": -1}),
            Rec("table", {"deg": 90}), Rec("dwell", {"seconds": 2.0}), Rec("spindle", {"on": True, "rpm": 3000}),
            Rec("movel", {"q": [0] * 6, "pose": _pose(0), "cut": True}),
            Rec("movel", {"q": [0] * 6, "pose": _pose(1000), "cut": True, "v": 10.0})]
    e = EST.estimate(recs)
    assert e.events["tool_change"] == 1 and e.events["stop"] == 1 and e.events["index"] == 1
    assert e.event_seconds == 0 and len(e.untimed) == 4 and e.cost == {}
    ev = EST.Events(tool_change_s=60, index_s=30, stop_s=120, spindle_start_s=5)
    rates = EST.Rates(currency="EUR", machine_per_h=36.0, tool_per_m={"B6": 2.0})
    e2 = EST.estimate(recs, events=ev, rates=rates)
    assert e2.event_seconds == pytest.approx(215.0) and not e2.untimed
    assert e2.cost["machine"] == pytest.approx(e2.seconds / 3600 * 36.0)
    assert e2.cost["tool B6"] == pytest.approx(2.0)                     # 1 m of cut at 2 per metre
    assert "energy" not in e2.cost and any("energy" in s for s in e2.not_costed)
    assert any("operator" in s for s in e2.not_costed)


def test_routes_are_ranked_and_tabled():
    fast = [Rec("movel", {"q": [0] * 6, "pose": _pose(0), "cut": True}),
            Rec("movel", {"q": [0] * 6, "pose": _pose(100), "cut": True, "v": 50.0})]
    slow = [Rec("movel", {"q": [0] * 6, "pose": _pose(0), "cut": True}),
            Rec("movel", {"q": [0] * 6, "pose": _pose(100), "cut": True, "v": 5.0})]
    ests = EST.compare({"milling": slow, "wire": fast})
    assert [e.name for e in ests] == ["wire", "milling"]
    t = EST.table_markdown(ests)
    assert t.count("\n") == 3 and "wire" in t.splitlines()[2]


try:
    from lithocam.studio.core import lc  # noqa: F401
    HAVE_CORE = True
except ImportError:
    HAVE_CORE = False


@pytest.mark.skipif(not HAVE_CORE, reason="_lithocam not built")
def test_api_estimate_and_compare_routes(tmp_path):
    from lithocam.studio import api, program
    from test_studio_api import write_dome_stl
    stl = tmp_path / "dome.stl"
    write_dome_stl(stl)
    s = api.Session("ur10e", material="granite")
    s.load_part(stl, stock_margin=3.0)
    s.set_work_frame([0.55, 0.15, 0.05])
    s.add_target("approach", joints=np.degrees(program.HOME["ur10e"]).tolist())
    for name, kw in (("Rough", dict(stepover=10.0, feed=600.0)), ("Fine", dict(stepover=4.0, feed=600.0))):
        p = s.program(name)
        p.add("set_tool", tool="W7")
        p.add("movej", target="approach", speed=20.0)
        p.add("raster", tool="W7", **kw)
        p.add("movej", target="approach")
    e = s.estimate("Fine", rates={"machine_per_h": 30.0, "currency": "EUR"})
    assert e["seconds"] > 0 and e["seconds"] <= e["seconds_stop_go"] and e["cost"]["machine"] > 0
    r = api.compare_routes(s, {"milling fine": "Fine", "milling rough": "Rough"})
    assert r["routes"][0]["name"] == "milling rough" and "| route |" in r["table"]
