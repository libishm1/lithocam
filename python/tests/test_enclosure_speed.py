# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Enclosure check speed (handoffs/enclosure_speed.md): the broad phase of enclosure.BodyCheck.path skips only samples
proven clear, so its records equal Tesseract's on every sample (a far body, a body just inside its clearance, an
outer-arc post between samples, a fixture turned by E1 toward a wall); a broad phase with shrunk bounds is caught.
The zone checks keep their values per exact input (records equal to the ones computed afresh). Every enclosure
value is EXAMPLE data."""
import math

import pytest

np = pytest.importorskip("numpy")
try:
    from lithocam.studio.core import lc  # noqa: F401
except ImportError:
    pytest.skip("_lithocam not built (bindings/); set LITHOCAM_CORE", allow_module_level=True)

from lithocam import cellscene, post  # noqa: E402
from lithocam.studio import enclosure, program  # noqa: E402

HOME = np.asarray(program.HOME["ur10e"], float)
W = "EXAMPLE"


def _backend(st):
    pytest.importorskip("tesseract_robotics")
    from lithocam.studio import planner
    be = planner.make_backend(st, program.CELLS)
    if be is None:
        pytest.skip("collision checks need tesseract-robotics")
    be.set_tool_mode("spindle")
    errs, _ = cellscene.prepare(be, st)
    assert errs == [], errs
    return be


def _box(name, typ, centre_mm, size_mm, clearance=0.0):
    return {"name": name, "type": typ, "shape": "box", "size_mm": list(size_mm),
            "origin": {"xyz": list(centre_mm), "rpy": [0, 0, 0]}, "clearance_mm": clearance, "source": W}


def _checks(be, st):
    """(BodyCheck with the broad phase, BodyCheck without) on one backend."""
    keep = enclosure.BodyCheck.broad
    try:
        enclosure.BodyCheck.broad = True
        on = enclosure.BodyCheck(be, enclosure.settings(st))
        enclosure.BodyCheck.broad = False
        off = enclosure.BodyCheck(be, enclosure.settings(st))
    finally:
        enclosure.BodyCheck.broad = keep
    assert on.ok and off.ok and on._bp is not None and off._bp is None
    return on, off


def _run(on, off, Q, E=None):
    """(records with the broad phase, records without, samples the broad phase skipped)."""
    s0 = enclosure.BROAD_COUNTS["skipped"]
    a = on.path(Q, E)
    k = enclosure.BROAD_COUNTS["skipped"] - s0
    return a, off.path(Q, E), k


def _least(off, Q, E=None):
    """Per sample, the least distance (mm) Tesseract reports from any moving link to a body (inf: none within the
    margin)."""
    d = np.full(len(Q), np.inf)
    for i, o, lk, dist, g, cert in off.path(Q, E):
        if cert == "sampled":
            d[i] = min(d[i], dist)
    return d


# ------------------------------------------------------------------ a far body: skipped, nothing changes
def test_a_far_body_is_skipped_and_the_records_are_the_same():
    """A wall 3.5 m behind the robot: the broad phase proves the raster samples clear (most are skipped) and the
    records (none) equal Tesseract's on every sample."""
    st = program.Station(robot="ur10e", enclosure={"bodies": [_box("far", "wall", [-3500, 0, 1000], [20, 6000, 3000],
                                                                    50.0)], "near_miss_mm": 10.0})
    on, off = _checks(_backend(st), st)
    t = np.linspace(0.0, 1.0, 200)
    Q = np.tile(HOME, (200, 1))
    Q[:, 0] += 0.2 * np.sin(6 * t)
    Q[:, 1] += 0.1 * np.cos(4 * t)
    Q[:, 3] += 0.3 * t
    a, b, k = _run(on, off, Q)
    assert a == b == []
    assert k >= 190


# ------------------------------------------------------------------ a body just inside its clearance
def _inside_case():
    """A box under the tool and a shoulder move that lowers the tool toward it; the clearance is set 5 mm beyond the
    least distance at the end (Tesseract's, with a 400 mm band), so the last samples are violations."""
    q0 = HOME.copy()
    r = program.load_robot("ur10e")
    p = r.link_transforms(q0)["tool0"][:3, 3] * 1000.0
    box = _box("bench", "load_station", [p[0], p[1], p[2] - 450.0], [400, 400, 200], 0.0)
    probe = program.Station(robot="ur10e", enclosure={"bodies": [dict(box)], "near_miss_mm": 400.0})
    be = _backend(probe)
    _, off = _checks(be, probe)
    up = None
    for sgn in (1.0, -1.0):
        qs = q0.copy()
        qs[1] += sgn * math.radians(10.0)
        if up is None or _least(off, qs[None])[0] > _least(off, up[None])[0]:
            up = qs
    Q = np.linspace(up, q0, 101)
    d = _least(off, Q)
    assert np.isfinite(d[-1]) and d[0] > d[-1] + 60.0, d[[0, -1]]
    clr = math.floor((d[-1] + 5.0) * 10.0) / 10.0
    st = program.Station(robot="ur10e", enclosure={"bodies": [dict(box, clearance_mm=clr)]})
    on, off = _checks(_backend(st), st)
    return on, off, Q


def test_a_body_just_inside_its_clearance_is_found_with_the_broad_phase():
    """The last samples of the approach are 5 mm inside the clearance: the broad phase skips the far start and still
    gives every record Tesseract gives (the violations at the end included)."""
    on, off, Q = _inside_case()
    a, b, k = _run(on, off, Q)
    assert a == b
    assert any(x[0] == len(Q) - 1 and x[5] == "sampled" and x[3] < x[4] for x in a)
    assert k > 0


def test_a_broad_phase_with_shrunk_bounds_is_caught(monkeypatch):
    """Planted fault: every link ball 40 mm smaller (a radius below 0 counts as 40 mm less distance). The broad phase
    then skips the last samples of the approach and the records differ from Tesseract's: the comparison above fails
    on it."""
    real = enclosure._cover_balls

    def shrunk(geom, O):
        b = real(geom, O)
        return None if b is None else [(c, r - 0.04) for c, r in b]
    monkeypatch.setattr(enclosure, "_cover_balls", shrunk)
    on, off, Q = _inside_case()
    a, b, _ = _run(on, off, Q)
    assert a != b and any(x[3] < x[4] for x in b)


# ------------------------------------------------------------------ between samples, and the table axis
def test_an_outer_arc_post_between_samples_is_found_with_the_broad_phase():
    """J1 from -35 to +35 deg in 15 samples past a post on the outer arc: the records with the broad phase are
    Tesseract's (swept violations between samples included)."""
    r = program.load_robot("ur10e")
    q0 = HOME.copy()
    q0[0] = 0.0
    p = r.link_transforms(q0)["tool0"][:3, 3] * 1000.0
    st = program.Station(robot="ur10e", enclosure={"bodies": [_box("post", "load_station",
                                                                    [p[0] * 1.08, p[1] * 1.08, 1000], [40, 40, 2000])]})
    on, off = _checks(_backend(st), st)
    Q = np.tile(q0, (15, 1))
    Q[:, 0] = np.linspace(math.radians(-35), math.radians(35), 15)
    a, b, _ = _run(on, off, Q)
    assert a == b and any(x[5].startswith("swept") for x in a)
    Q2 = np.tile(q0, (2, 1))
    Q2[:, 0] = [math.radians(-35), math.radians(35)]
    assert on.contact(Q2) and off.contact(Q2)


def test_a_fixture_turned_by_e1_toward_a_wall_is_found_with_the_broad_phase():
    """A jig off the centre of a table driven as E1, a wall beside the table above its top: E1 turns the jig toward
    the wall with the arm still. The records with the broad phase equal Tesseract's, the last samples inside the
    clearance included (the table axis counts in the bound)."""
    def station(clr, band=None):
        enc = {"bodies": [_box("splash", "splash_wall", [800, -480, 550], [1200, 20, 300], clr)]}
        if band is not None:
            enc["near_miss_mm"] = band
        return program.Station(robot="ur10e", work_xyz=[0.8, 0.0, 0.2],
                               turntable={"diameter": 0.8, "height": 0.04, "driven": "e1",
                                          "e1_limits_deg": [-360, 360], "e1_speed_deg_s": 30, "e1_max_step_deg": 10},
                               fixtures=[{"name": "jig", "size_mm": [100, 100, 200],
                                          "origin": {"xyz": [300, 0, 250], "rpy": [0, 0, 0]}, "on_turntable": True,
                                          "touches_part": False}], enclosure=enc)
    probe = station(0.0, 400.0)
    _, off = _checks(_backend(probe), probe)
    Q = np.tile(HOME, (91, 1))
    best = None
    for sgn in (1.0, -1.0):
        E = np.radians(np.linspace(0.0, sgn * 90.0, 91))
        d = _least(off, Q, E)
        if best is None or d[-1] < best[1][-1]:
            best = (E, d)
    E, d = best
    assert np.isfinite(d[-1]) and d[0] > d[-1] + 60.0, d[[0, -1]]
    st = station(math.floor((d[-1] + 5.0) * 10.0) / 10.0)
    on, off = _checks(_backend(st), st)
    a, b, k = _run(on, off, Q, E)
    assert a == b and k > 0
    assert any(x[0] == len(Q) - 1 and x[3] < x[4] for x in a)


# ------------------------------------------------------------------ the zones keep their values
def test_the_zone_records_are_the_values_computed_afresh(monkeypatch):
    """check_zones keeps frames, values and IK samples per exact input: its records equal the ones of a run where
    each is computed afresh (memos that never hit), on joint and linear moves of the TCP, a flange capsule and the
    elbow (a link point: IK samples)."""
    r = program.load_robot("ur10e")
    tf = r.link_transforms(HOME)
    tool = tf["tool0"][:3, 3] * 1000.0
    zones = [{"name": "near", "kind": "keep_out", "shape": "box", "size_mm": [300, 300, 300],
              "origin": {"xyz": [tool[0] + 120, tool[1], tool[2]], "rpy": [0, 0, 0]}, "source": W},
             {"name": "cell", "kind": "keep_in", "shape": "box", "size_mm": [2600, 2600, 2000],
              "origin": {"xyz": [0, 0, 600], "rpy": [0, 0, 0]}, "source": W}]
    tm = {"spheres": [{"frame": "tcp", "xyz_mm": [0, 0, 0], "radius_mm": 30},
                      {"frame": "forearm_link", "xyz_mm": [0, 0, 0], "radius_mm": 60, "name": "elbow"}],
          "capsules": [{"frame": "flange", "a_mm": [0, 0, 0], "b_mm": [0, 0, 150], "radius_mm": 40}], "source": W}
    s = enclosure.settings(program.Station(robot="ur10e", enclosure={"zones": zones, "tool_model": tm,
                                                                      "near_miss_mm": 50.0}))
    tcp = np.eye(4)
    tcp[2, 3] = 0.15
    r.tcp_offset = tcp
    recs = [post.Rec("tool", {"id": "T", "tcp": tcp.tolist()})]
    q = HOME.copy()
    for k in range(12):
        q = q.copy()
        q[0] += 0.05 * (1 if k % 4 else -1)
        q[4] += 0.03
        if k % 3 == 2:
            recs.append(post.Rec("movel", {"q": q.tolist(), "pose": np.asarray(r.tcp(q), float).tolist()}))
        else:
            recs.append(post.Rec("movej", {"q": q.tolist()}))
    hits, asks = [0], [0]

    class Counting(dict):           # the memo as shipped, counting its hits
        def get(self, key, default=None):
            hits[0] += key in self
            return dict.get(self, key, default)

    class Fresh(dict):              # a memo that never hits: every frame, value and IK path computed afresh
        def get(self, key, default=None):
            asks[0] += 1
            return default
    monkeypatch.setattr(enclosure, "_MEMO", Counting)
    got = enclosure.check_zones(r, recs, s)
    assert got and {x["state"] for x in got} <= {"violation", "near_miss"} and hits[0] > 0
    monkeypatch.setattr(enclosure, "_MEMO", Fresh)
    assert enclosure.check_zones(r, recs, s) == got and asks[0] > 0
    # the kept frames are _frames's, bit for bit, whichever frame of a pose comes first
    monkeypatch.setattr(enclosure, "_MEMO", dict)
    zf = enclosure._ZoneFrames(r)
    for k, x in enumerate(recs[1:6]):
        q = np.asarray(x.data["q"], float)
        order = ("tcp", "flange", "forearm_link", "wrist_2_link") if k % 2 else \
            ("wrist_2_link", "flange", "forearm_link", "tcp")
        for fr in order:
            want = enclosure._frames(r, {"frame": fr}, q, tcp)[0]
            assert zf({"frame": fr}, q, tcp).tobytes() == want.tobytes(), fr
