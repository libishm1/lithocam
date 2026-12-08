"""Cut markers on the posted records of a positioner plan (integration diagnosis item 2, 2026-12-06): every record a positioner
path produces carries the cutting data the native expansion writes ("cut", the feed "v", "plunge") on its cutting samples and
none on links, ramps and reorientations, so a record-stream consumer (the post validator) finds the cutting samples. The
producers: records_for_post (movej, movel, movec), hold_axes, expand_per_setup (part bodies and the joining ramps), _ramp."""
import collections
import math
import types

import numpy as np
import pytest

pytest.importorskip("lithocam.studio.core")
pytest.importorskip("tesseract_robotics")

from lithocam import post  # noqa: E402
from lithocam.studio import planner, positioner_plan as pp, program  # noqa: E402
from test_positioner_statue import _pos_station, _rough_steps, cell  # noqa: E402,F401
from test_positioner_setup_tilt import _stone_station, _two_setup_program  # noqa: E402

UP = [0.0, -math.pi / 2, math.pi / 2, 0.0, 0.0, 0.0]          # the arm folded up: clear for E2 turns and small tilts (EXAMPLE)
MOTIONS = ("movej", "movel", "movec")


def marks(r):
    """The cutting data of a motion record: (cut flag, feed v, plunge flag)."""
    return bool(r.data.get("cut")), r.data.get("v"), bool(r.data.get("plunge"))


def _part_records(k, e_end=0.0, e_via=0.0):
    """EXAMPLE records of one part as the native expansion writes them: an approach movej (no cut data), a rapid movel at
    the cell's rapid speed, a plunge and a feed (cut + feed, the plunge flag), a cutting arc, a retract. Each carries a tag
    so the posted copy can be matched to it."""
    pose = np.eye(4).tolist()
    d = [("movej", {"q": list(UP), "e1": e_end}),
         ("movel", {"q": list(UP), "pose": pose, "v": 100.0, "e1": e_end}),
         ("movel", {"q": list(UP), "pose": pose, "cut": True, "v": 500.0 / 60.0, "plunge": True, "e1": e_end}),
         ("movel", {"q": list(UP), "pose": pose, "cut": True, "v": 1000.0 / 60.0, "e1": e_end}),
         ("movec", {"q": list(UP), "q_via": list(UP), "pose": pose, "cut": True, "v": 1000.0 / 60.0, "e1": e_end,
                    "e1_via": e_via}),
         ("movel", {"q": list(UP), "pose": pose, "v": 100.0, "e1": e_end})]
    return [post.Rec(kind, dict(data, tag="p{}-{}".format(k, i))) for i, (kind, data) in enumerate(d)]


def test_records_for_post_and_hold_axes_keep_the_cut_data_of_every_motion_kind():
    st = types.SimpleNamespace(positioner={"fixed_tilt_deg": 20.0})
    src = _part_records(0, e_end=45.0, e_via=30.0)
    out = pp.records_for_post(st, src)
    assert [r.kind for r in out] == [r.kind for r in src]
    for a, b in zip(src, out):
        assert marks(b) == marks(a), (b.kind, b.data)
        assert b.data["e1"] == 20.0 and b.data["e2"] == 45.0
    assert out[4].data["e2_via"] == 30.0 and out[4].data["e1_via"] == 20.0
    # a held bare motion (no E1/E2 of its own) keeps its cut data when the gate writes the held axes
    bare = [out[3], post.Rec("movel", {"q": list(UP), "pose": np.eye(4).tolist(), "cut": True, "v": 1000.0 / 60.0,
                                       "axes": "hold"}),
            post.Rec("movel", {"q": list(UP), "pose": np.eye(4).tolist(), "v": 100.0, "axes": "hold"})]
    held = pp.hold_axes(bare)
    assert [marks(r) for r in held] == [marks(r) for r in bare]
    assert all(r.data["e1"] == 20.0 and r.data["e2"] == 45.0 for r in held)


def test_a_ramp_carries_no_cut_data(tmp_path):
    st = _pos_station(tmp_path)
    be = types.SimpleNamespace(in_collision_swept=lambda qa, qb, ea, eb: False)
    recs, why = pp._ramp(be, st, UP, (0.0, 0.0), (20.0, 35.0))
    assert not why and len(recs) == 7
    assert all(r.kind == "movej" and marks(r) == (False, None, False) for r in recs)


def _marked_parts():
    seen = []

    def fn(st_k, robot, prog, tools, part, q0, mfp, progress, be, leftover, cancel, mode):
        k = len(seen)
        seen.append(k)
        recs = [post.Rec("start", {"name": "p"})] + _part_records(k, e_end=10.0 * k) + [post.Rec("end")]
        return program.Expansion(segments=[types.SimpleNamespace(ok=np.array([True]), q=np.zeros((1, 6)))], records=recs,
                                 messages=[], key="m{}".format(k), collisions=True)
    return fn


def test_expand_per_setup_keeps_the_parts_cut_data_and_marks_no_reorientation(tmp_path):
    st = _stone_station(tmp_path)
    st.positioner["setup_tilts"] = [0.0, 30.0]
    ex = pp.expand_per_setup(st, program.load_robot("kr120"), _two_setup_program(), {}, None, _marked_parts())
    assert not ex.errors, ex.errors
    want = {r.data["tag"]: marks(r) for k in (0, 1) for r in _part_records(k)}
    mv = [r for r in ex.records if r.kind in MOTIONS]
    tagged = [r for r in mv if "tag" in r.data]
    ramps = [r for r in mv if "tag" not in r.data]
    assert sorted(r.data["tag"] for r in tagged) == sorted(want)              # every part record posted once
    assert all(marks(r) == want[r.data["tag"]] for r in tagged), [(r.data["tag"], marks(r)) for r in tagged]
    assert ramps and all(r.kind == "movej" and marks(r) == (False, None, False) for r in ramps)
    assert sum(marks(r)[0] for r in mv) == 6                                  # 3 cutting samples per part


def test_a_clean_positioner_roughing_posts_the_native_cut_data_on_every_sample(cell, monkeypatch):
    """The clean fixture of test_positioner_statue (100 x 100 x 40 mm block, DKP750-2 HW at tilt 0, collisions on). The cutting
    samples are the planner's own move kinds (program.FEED_KINDS) of the roughing step; every posted motion of the step is
    marked exactly as its kind (cut + feed v > 0 on feed and plunge samples, no cut and the cell's rapid speed on links), and
    gate_records posts the same cut data the native expansion wrote."""
    import test_statue_studio as tss
    tmp, tools, _ = cell
    V = np.array([[x, y, z] for z in (0.0, 40.0) for y in (-50.0, 50.0) for x in (-50.0, 50.0)])
    quad = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
    F = np.array([t for q in quad for t in ((q[0], q[1], q[2]), (q[0], q[2], q[3]))])
    tss._write_stl(tmp / "part.stl", V, F)
    tris = tss.cam.load_stl(tmp / "part.stl")
    st = _pos_station(tmp, density=400.0)
    plans = []
    real = program._plan_cl

    def spy(*a, **k):
        pl = real(*a, **k)
        plans.append(pl)
        return pl
    monkeypatch.setattr(program, "_plan_cl", spy)
    be = planner.make_backend(st, program.CELLS)
    from cable_example import EXAMPLE_BODY_CLEARANCE, example_cable
    example_cable(st)                      # TEST fixture cell data a machine post needs (clearances, cell setup; 2026-12-06)
    st.body_clearance = dict(EXAMPLE_BODY_CLEARANCE, **(st.body_clearance or {}))   # the class gaps the fixture lacks
    st.programs = [program.Program("R", _rough_steps("0,0"))]      # the station's program (dev/paged-posts key)
    ex = program.expand(st, program.load_robot("kr120"), st.programs[0], tools,
                        (tris, tss.cam.trimesh(tris)), backend=be)
    assert ex.collisions is True and not ex.errors and ex.unreachable == 0, (ex.errors[:3], ex.unreachable)
    # the tool library, as Session.post and the studio pass it: the post validator derives a cut from the tool radius
    # (a sample at the stock's edge is a cut only with it; without the library it is a non-cutting motion, fail closed)
    out = program.gate_records(st, ex, tools=tools)
    native = [r for r in ex.records if r.kind in MOTIONS]
    posted = [r for r in out if r.kind in MOTIONS]
    assert len(posted) == len(native)
    assert [marks(r) for r in posted] == [marks(r) for r in native]           # the positioner post keeps the native cut data
    rough = [pl for pl in plans if not pl.done and pl.rmoves]
    assert len(rough) == 1 and not rough[0].spans
    kinds = [m[0] for m in rough[0].rmoves]
    cut_kind = [k in program.FEED_KINDS for k in kinds]
    assert sum(cut_kind) > 0 and kinds.count("rapid") > 0
    # the step's motions are HOME, then one record per planned sample, then HOME
    step = posted[1:-1]
    assert len(step) == len(kinds), (len(step), len(kinds))
    assert [marks(r)[0] for r in step] == cut_kind, collections.Counter(zip(kinds, (marks(r)[0] for r in step)))
    for kind, r in zip(kinds[1:], step[1:]):
        if kind in program.FEED_KINDS:
            assert r.kind == "movel" and r.data["v"] > 0 and bool(r.data.get("plunge")) == (kind == "plunge")
        else:
            assert r.kind == "movel" and r.data["v"] == float(st.rapid_speed) and not r.data.get("plunge")
