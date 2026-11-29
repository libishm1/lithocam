# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Tolerance profile (studio/tolerance.py): the budget arithmetic, the identity profile ("current") that keeps
today's behaviour exactly, today's constants as listed, derived values written only into the steps of a known stage,
unset stages left alone, overrides, and the conservative threshold of a sphere-chain check."""
import json
import math

import numpy as np
import pytest

from lithocam.studio import tolerance as TP

pytest.importorskip("lithocam.studio.core")

from lithocam import statue as S  # noqa: E402
from lithocam.studio import catalog, planner, program, statue_ops  # noqa: E402

from test_statue_studio import FIN, _station, cell  # noqa: E402,F401


def test_budget_share_is_the_root_sum_square_rule():
    for T in (0.1, 0.3, 2.0):
        for delta in (0.05, 0.10, 0.25):
            for k in (1, 2, 3):
                e = TP.budget_share(T, delta, k)
                assert math.isclose(math.sqrt(T * T + k * e * e), (1 + delta) * T, rel_tol=1e-12)
    assert math.isclose(TP.budget_share(0.3, 0.10, 2), 0.3 * math.sqrt(0.105), rel_tol=1e-12)
    with pytest.raises(ValueError):
        TP.budget_share(0.0)


def test_derived_values_round_down_and_follow_the_stage():
    p = TP.ToleranceProfile.suggested()
    f = p.derive("finish")
    assert f["T_mm"] == 0.3 and f["chord_tol_mm"] == pytest.approx(0.097) and f["simplify_tol_mm"] == pytest.approx(0.048)
    assert f["chord_tol_mm"] <= TP.budget_share(0.3) and f["scallop_min_mm"] == 0.3
    d = p.derive("detail")
    assert d["chord_tol_mm"] == pytest.approx(0.048) and d["simplify_tol_mm"] == pytest.approx(0.024)
    assert p.derive("rough")["chord_tol_mm"] == pytest.approx(0.648)
    with pytest.raises(ValueError):
        p.derive("polish")


def test_current_constants_are_todays_values():
    """CURRENT lists today's values; this fails when one of them changes without the profile following."""
    assert TP.CURRENT["chord_tol_mm"] == S.CHORD_TOL
    sig = statue_ops.CutterGuard.__init__.__defaults__
    assert TP.CURRENT["guard_tol_mm"] in sig
    assert TP.CURRENT["guard_sphere_step_mm"] == statue_ops.CutterGuard.CUTTING_STEP_MM
    assert TP.CURRENT["collision_piece_mm"] == planner.MESH_PIECE_MM
    assert TP.CURRENT["readback_text_mm"] == program.READBACK_TEXT_MM
    assert TP.CURRENT["readback_fk_mm"] == program.READBACK_FK_MM
    for kind in ("statue_finish5", "statue_rest"):
        dp = catalog.default_params(catalog.BY_ID[kind])
        assert dp["chord_tol"] == TP.CURRENT["chord_tol_mm"] and dp["field_cell"] == TP.CURRENT["field_cell_mm"]


def _station_dict():
    return {"programs": [{"name": "Finish", "steps": [
        {"kind": "movej", "params": {"joints": [0, 0, 0, 0, 30, 0]}},
        {"kind": "statue_finish5", "params": dict(FIN, table="e1")},
        {"kind": "statue_rest", "params": {"tool": "TB1", "tolerance": 0.02}},
        {"kind": "statue_trace", "params": {"tool": "V30", "tolerance": 0.02}},
        {"kind": "statue_rough", "params": {"tool": "R8", "tolerance": 0.05}},
        {"kind": "raster", "params": {"tolerance": 0.01}}]}]}


def test_current_profile_is_the_identity():
    st = _station_dict()
    out, changes = TP.apply_to_station(st, TP.ToleranceProfile.current())
    assert changes == [] and out == st and out is not st
    assert TP.ToleranceProfile.from_dict({"name": "current"}).identity
    assert TP.ToleranceProfile.current().derive("finish")["chord_tol_mm"] is None


def test_profile_writes_only_known_stages_and_keeps_unset_stages():
    st = _station_dict()
    prof = TP.ToleranceProfile(name="finish only", machining_mm={"finish": 0.3})
    out, changes = TP.apply_to_station(st, prof)
    steps = out["programs"][0]["steps"]
    assert steps[1]["params"]["chord_tol"] == pytest.approx(0.097)
    assert steps[1]["params"]["tolerance"] == pytest.approx(0.048)
    for k in (2, 3, 4):                        # detail and rough: no T stated, untouched
        assert steps[k]["params"] == st["programs"][0]["steps"][k]["params"]
    assert steps[5] == st["programs"][0]["steps"][5] and steps[0] == st["programs"][0]["steps"][0]
    assert {c["step"] for c in changes} == {1}
    assert out["tolerance_profile"]["machining_mm"] == {"finish": 0.3}
    rows = TP.report(out, prof, decimate_mm=0.6, robot_rt_mm=0.10)
    detail = [r for r in rows if r["stage"] == "detail"]
    assert detail and all(r["checks"][0][1].startswith("unset") for r in detail)
    fin = [r for r in rows if r["kind"] == "statue_finish5"][0]
    assert any(c[0] == "part_mesh" for c in fin["checks"])      # 0.6 mm decimation exceeds the 0.097 mm share


def test_previous_chain_of_a_rest_step_follows_the_profile():
    """A rest step regenerates the earlier steps of its `previous` chain for its region: they take the profile's
    values too, so the region comes from the passes that run."""
    st = _station_dict()
    chain = [{"kind": "statue_finish5", "tool": {"id": "B6"}, "params": dict(FIN)}]
    st["programs"][0]["steps"][2]["params"]["previous"] = json.dumps(chain)
    out, changes = TP.apply_to_station(st, TP.ToleranceProfile.uniform(1.0))
    got = json.loads(out["programs"][0]["steps"][2]["params"]["previous"])
    want = TP.ToleranceProfile.uniform(1.0).derive("finish")
    assert got[0]["params"]["chord_tol"] == want["chord_tol_mm"]
    assert got[0]["params"]["tolerance"] == want["simplify_tol_mm"]
    assert any(c["param"] == "previous" for c in changes)
    same, _ = TP.apply_to_station(st, TP.ToleranceProfile.current())
    assert same["programs"][0]["steps"][2]["params"]["previous"] == json.dumps(chain)


def test_nested_chains_equal_the_steps_they_were_copied_from():
    """A later rest step's chain holds the earlier rest step with that step's own chain inside. After a profile every
    entry, at every depth, equals the step it was copied from (the generator's cache keys then match)."""
    entry = lambda s: {"kind": s["kind"], "tool": {"id": s["params"]["tool"]},
                       "params": {k: v for k, v in s["params"].items() if k != "tool"}}
    fin = {"kind": "statue_finish5", "params": dict(FIN)}
    rest1 = {"kind": "statue_rest", "params": {"tool": "TB1", "tolerance": 0.02, "scallop": 1.0,
                                               "previous": json.dumps([entry(fin)])}}
    rest2 = {"kind": "statue_rest", "params": {"tool": "TB1", "tolerance": 0.02, "scallop": 0.5,
                                               "previous": json.dumps([entry(fin), entry(rest1)])}}
    st = {"programs": [{"name": "P", "steps": [fin, rest1, rest2]}]}
    for prof in (TP.ToleranceProfile.suggested(), TP.ToleranceProfile.uniform(1.0)):
        out, _ = TP.apply_to_station(st, prof)
        steps = out["programs"][0]["steps"]
        own = {json.dumps({k: v for k, v in s["params"].items() if k != "tool"}, sort_keys=True) for s in steps}
        seen = []

        def walk(text):
            for e in json.loads(text):
                seen.append(json.dumps(e["params"], sort_keys=True) in own)
                if e["params"].get("previous"):
                    walk(e["params"]["previous"])
        walk(steps[2]["params"]["previous"])
        assert len(seen) == 3 and all(seen), (prof.name, seen)


def test_overrides_win_per_stage_and_globally():
    p = TP.ToleranceProfile(machining_mm={"finish": 0.3, "detail": 0.15},
                            overrides={"finish": {"chord_tol_mm": 0.08}, "simplify_tol_mm": 0.01})
    f, d = p.derive("finish"), p.derive("detail")
    assert f["chord_tol_mm"] == 0.08 and f["simplify_tol_mm"] == 0.01 and d["simplify_tol_mm"] == 0.01
    q = TP.ToleranceProfile(machining_mm={}, overrides={"chord_tol_mm": 0.1})
    assert q.derive("detail")["chord_tol_mm"] == 0.1 and q.derive("detail")["simplify_tol_mm"] == pytest.approx(0.05)
    r = TP.ToleranceProfile.from_dict(json.loads(json.dumps(p.to_dict())))
    assert r.derive("finish") == f


def test_sphere_chain_threshold_never_passes_what_the_exact_check_refuses():
    """A capsule of radius r against point obstacles: spheres every h along the axis read at least
    r - sqrt((r - p)^2 + h^2 / 4) where the exact penetration is p; with the threshold check_resolution(tol, h, r) a
    sphere check refuses every pose the exact check refuses (penetration > tol)."""
    rng = np.random.default_rng(7)
    for r, h, tol in ((8.0, 2.0, 0.3), (3.0, 2.0, 0.3), (3.0, 1.0, 0.1), (1.0, 0.5, 0.05)):
        L = 20.0
        n = int(math.ceil(L / h))
        t = np.linspace(0.0, L, n + 1)
        C = np.c_[np.zeros_like(t), np.zeros_like(t), t]
        thr = TP.check_resolution(tol, h, r)
        Q = np.c_[rng.uniform(-r, r, 20000), rng.uniform(-r, r, 20000), rng.uniform(0, L, 20000)]
        exact = r - np.hypot(Q[:, 0], Q[:, 1])
        spheres = r - np.min(np.linalg.norm(Q[:, None, :] - C[None, :, :], axis=2), axis=1)
        refuse_exact = exact > tol
        assert refuse_exact.any()
        assert np.all(spheres[refuse_exact] > thr), (r, h, tol)
        # the threshold is tight for a point midway between two spheres
        mid = np.array([[0.0, r - tol, t[0] + 0.5 * (t[1] - t[0])]])
        sm = r - np.min(np.linalg.norm(mid[:, None, :] - C[None, :, :], axis=2), axis=1)
        assert sm[0] == pytest.approx(r - math.sqrt((r - tol) ** 2 + (t[1] - t[0]) ** 2 / 4))
    assert TP.sphere_underread(2.0, 8.0) == pytest.approx(0.0625)


def test_current_profile_plans_exactly_as_today_and_a_profile_moves_the_chord(cell):  # noqa: F811
    tmp, tools, part = cell
    st = _station("irb6700", [2.0, 0.0, 0.9], {"diameter": 0.12, "height": 0.02, "driven": "e1",
                                                "e1_limits_deg": [-400, 400], "e1_speed_deg_s": 30,
                                                "e1_max_step_deg": 10}, tmp)
    robot = program.load_robot("irb6700")
    base = {"programs": [{"name": "F", "steps": [{"kind": "movej", "params": {"joints": [0, 0, 0, 0, 30, 0]}},
                                                  {"kind": "setup", "params": {"yaw": 0.0}},
                                                  {"kind": "statue_finish5", "params": dict(FIN, table="e1")}]}]}

    def run(d):
        statue_ops.REPORTS.clear()
        prog = program.Program("F", [program.Step(s["kind"], s["params"]) for s in d["programs"][0]["steps"]])
        ex = program.expand(st, robot, prog, tools, part)
        rep = dict(statue_ops.REPORTS["statue_finish5[e1 z 42,54]"])
        return ex, rep

    ex0, rep0 = run(base)
    cur, _ = TP.apply_to_station(base, TP.ToleranceProfile.current())
    ex1, rep1 = run(cur)
    assert len(ex0.records) == len(ex1.records) and ex0.errors == ex1.errors
    for a, b in zip(ex0.records, ex1.records):
        assert a.kind == b.kind
        if "pose" in a.data:
            assert np.array_equal(np.asarray(a.data["pose"]), np.asarray(b.data["pose"]))
    assert rep0.get("chord_tol_mm") == rep1.get("chord_tol_mm") == 0.5 * S.CHORD_TOL
    coarse, ch = TP.apply_to_station(base, TP.ToleranceProfile.uniform(1.0))
    assert [c["param"] for c in ch] == ["chord_tol", "tolerance"]
    ex2, rep2 = run(coarse)
    want = TP.ToleranceProfile.uniform(1.0).derive("finish")["chord_tol_mm"]
    assert rep2["chord_tol_mm"] == pytest.approx(0.5 * want)
    assert rep2.get("chord_points_added", 0) <= rep0.get("chord_points_added", 0)
