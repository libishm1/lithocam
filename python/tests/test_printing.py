# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Robot printing: G-code reading (arcs, modes, A-axis .ngc), slicer layer counts and path lengths, flow
arithmetic, deposition volume, buildability, the cell I/O extruder and the posts with read-back."""
import math
import os
from pathlib import Path

import numpy as np
import pytest

from cable_example import EXAMPLE_CABLE, example_cable  # noqa: E402,F401

from lithocam import cell_io, post
from lithocam.printing import buildability, deposit, extrusion, gcode, geom, materials, slicer
from needs_core import needs_core  # noqa: E402

# real inputs that are not shipped: a gyroid sparse-infill coupon sliced with arcs (.gcode.3mf) and an example
# cylinder .ngc; set these variables to run the two tests that read them
COUPON = Path(os.environ.get("LITHOCAM_ARC_SAMPLE", "") or "-missing-")
CYL_SAMPLE = Path(os.environ.get("LITHOCAM_NGC_SAMPLE", "") or "-missing-")


# ---------------------------------------------------------------- G-code
def test_arc_ij_semicircle_length_and_points():
    tp = gcode.parse(None, text="G21\nG90\nM82\nG92 E0\nG1 X10 Y0 Z0.2 F600\nG3 X-10 Y0 I-10 J0 E5 F600\n")
    i = int(np.where(tp.kind == 3)[0][0])
    assert tp.length[i] == pytest.approx(math.pi * 10, rel=1e-9)
    P = tp.poly[i]
    assert np.allclose(np.linalg.norm(P[:, :2], axis=1), 10, atol=1e-9)
    assert P[len(P) // 2, 1] > 9.9                      # counter-clockwise from +x passes through +y
    assert tp.extruding[i] and tp.e[i] == pytest.approx(5)


def test_arc_clockwise_r_form_and_large_arc():
    # G2 with R: the quarter arc (R > 0) and the three-quarter arc (R < 0) between the same points
    t1 = gcode.parse(None, text="G1 X0 Y10 F600\nG2 X10 Y0 R10 E1\n")
    t2 = gcode.parse(None, text="G1 X0 Y10 F600\nG2 X10 Y0 R-10 E1\n")
    assert t1.length[-1] == pytest.approx(math.pi * 10 / 2, rel=1e-6)
    assert t2.length[-1] == pytest.approx(3 * math.pi * 10 / 2, rel=1e-6)


def test_helix_full_turn_with_p_and_plane_g18():
    t = gcode.parse(None, text="G1 X10 Y0 Z0 F600\nG3 X10 Y0 Z2 I-10 J0 P1 E1\n")
    assert t.length[-1] == pytest.approx(math.hypot(2 * math.pi * 10, 2), rel=1e-9)
    t = gcode.parse(None, text="G18\nG1 X10 Y0 Z0 F600\nG3 X-10 Z0 I-10 K0 E1\n")
    P = t.poly[-1]
    assert np.allclose(np.hypot(P[:, 0], P[:, 2]), 10, atol=1e-9) and np.allclose(P[:, 1], 0)


def test_relative_modes_g92_retractions_layers_records():
    txt = "\n".join(["M104 S215", "M140 S60", "M83", "G1 Z0.2 F1200", "G1 X10 E1", "G1 E-0.8", "G91",
                     "G1 X10 E1", "G90", "G1 E0.8", "G1 Z0.4", "G1 X0 E1", "M106 S128", "G92 X100 Y0",
                     "G1 X110 E1", "G2 X120 Y0 I5 J0 E1"])
    t = gcode.parse(None, text=txt)
    assert t.retractions == 1
    assert t.n_layers == 2 and t.layer_z == [0.2, 0.4]
    assert t.end[4][0] == pytest.approx(20.0)            # G91: X10 relative
    assert t.end[-2][0] == pytest.approx(110.0)          # G92 X100 sets the position without motion
    kinds = [r[1] for r in t.records]
    assert kinds == ["nozzle_temp", "bed_temp", "fan"]
    assert t.lengths()[0] == pytest.approx(10 + 10 + 20 + 10 + math.pi * 5)


def test_spiral_gcode_counts_layers_per_turn():
    pts = []
    for k in range(400):
        a = 2 * math.pi * k / 100
        pts.append("G1 X{:.4f} Y{:.4f} Z{:.4f} E{:.4f}".format(20 * math.cos(a), 20 * math.sin(a), 0.2 + 0.002 * k,
                                                              0.01 * (k + 1)))
    txt = "; layer_height = 0.2\nM82\nG1 X20 Y0 Z0.2 F600\n" + "\n".join(pts)
    t = gcode.parse(None, text=txt)
    assert 3 <= t.n_layers <= 5


def test_a_axis_ngc_header_and_broken_a():
    good = "#5 = 3.0\nG1 F3000 X0 Y0 Z0 A[#5*0]\nG1 F3000 X100 Y0 Z0 A[#5*10]\n"
    t = gcode.parse(None, text=good)
    assert t.e_axis == "A" and t.multiplier == 3.0 and not t.issues
    assert t.e[-1] == pytest.approx(30.0)
    bad = "G1 F3000 X0 Y0 Z0 A[#50]\nG1 F3000 X100 Y0 Z0 A[#510]\n"
    t = gcode.parse(None, text=bad)
    assert any("without '*'" in s for s in t.issues) and any("#5 = <value>" in s for s in t.issues)
    assert t.extruding[-1]


@pytest.mark.skipif(not CYL_SAMPLE.exists(), reason="set LITHOCAM_NGC_SAMPLE to an example cylinder .ngc")
def test_cylinder_example_ngc_reports_both_defects():
    t = gcode.parse(CYL_SAMPLE)
    s = t.summary()
    assert s["layers"] == 36 and s["layer_height_mm"] == pytest.approx(20.0)
    assert any("without '*'" in x for x in t.issues)
    assert any("#5 = <value>" in x for x in t.issues)


@pytest.mark.skipif(not COUPON.exists(), reason="set LITHOCAM_ARC_SAMPLE to a gyroid coupon .gcode.3mf")
def test_arc_loss_on_gyroid_coupon():
    """Lines-only reading of the gyroid sparse infill loses most of its path; the arc-aware reading keeps it."""
    r = gcode.arc_loss(COUPON, "Sparse infill")
    assert r["lines_only_loss"] > 0.5                        # 76 % lost without arcs
    assert abs(r["chord_error"]) < 0.06 and r["chord"] < r["arc"]
    t = gcode.parse(COUPON)
    assert t.summary()["arc_moves_extruding"] > 10000
    assert t.setting("nozzle_diameter") == "0.4"


# ---------------------------------------------------------------- slicer
def test_planar_box_layer_count_and_perimeter_lengths():
    b = extrusion.bead(4.0, height=2.0)
    job = slicer.planar(geom.box_mesh(40, 30, 10), b, 30.0, perimeters=2, infill="none")
    assert len(job.layers) == 5
    lens = sorted(round(p.length(), 6) for p in job.layers[0].paths)
    assert lens == pytest.approx([2 * (28 + 18), 2 * (36 + 26)], abs=1e-6)
    assert all(abs(L.z - 2.0 * (k + 1)) < 1e-9 for k, L in enumerate(job.layers))


@pytest.mark.parametrize("infill", ["lines", "grid", "honeycomb"])
def test_planar_infill_inside_region(infill):
    b = extrusion.bead(2.0, height=1.0)
    job = slicer.planar(geom.cylinder_mesh(30, 3, 48), b, 20.0, perimeters=1, infill=infill, infill_spacing=6.0)
    pts = np.vstack([p.points[:, :2] for L in job.layers for p in L.paths if p.kind == "infill"])
    assert len(pts) > 10 and np.linalg.norm(pts, axis=1).max() <= 30 - 1.0 + 1e-6


def test_spiral_continuous_rising_one_turn_per_layer():
    b = extrusion.bead(4.0, height=2.0)
    job = slicer.spiral(geom.cylinder_mesh(40, 20, 64), b, 30.0)
    P = np.vstack([p.points for _, p in job.paths()])
    assert len(job.layers) == 10
    assert np.all(np.diff(P[:, 2]) >= -1e-12) and P[-1, 2] == pytest.approx(20.0)
    assert np.linalg.norm(np.diff(P, axis=0), axis=1).max() < 2.1
    r = 40 * math.cos(math.pi / 64) - 2.0                 # the inset wall line of the 64-gon, approximately
    assert job.stats()["extrude_mm"] == pytest.approx(10 * 2 * math.pi * r, rel=0.02)


def test_nonplanar_dome_top_shell_follows_surface_within_tilt():
    b = extrusion.bead(4.0, height=2.0)
    job = slicer.nonplanar(geom.dome_mesh(60, 25, 5, n=64, rings=24), b, 30.0, curved_layers=3, max_tilt_deg=25)
    top = job.layers[-1].paths
    assert top and all(p.axis is not None for p in top)
    tris = geom.dome_mesh(60, 25, 5, n=64, rings=24)
    xs = np.linspace(-62, 62, 249)
    Z = geom.heightfield(tris, xs, xs)
    dev = []
    for p in top:
        z = geom.sample_grid(Z, xs, xs, p.points[:, :2])
        ok = ~np.isnan(z)
        dev.append(np.abs(p.points[ok, 2] - z[ok]))
        tilt = np.degrees(np.arccos(np.clip(p.axis[:, 2], -1, 1)))
        assert tilt.max() <= 25 + 1e-6
    dev = np.concatenate(dev)
    # the slicer samples the surface on a 2 mm height map: within half a layer at the steep rim, close elsewhere
    assert np.median(dev) < 0.05 and dev.max() < 1.0
    assert job.meta["planar_layers"] > 0 and job.meta["max_bead_height_mm"] <= 4.0 + 1e-6


# ---------------------------------------------------------------- extrusion and deposition
def test_bead_area_flow_and_inverse():
    assert extrusion.bead_area(4, 2) == pytest.approx(2 * 2 + math.pi)
    assert extrusion.bead_area(50, 20, "rectangle") == pytest.approx(1000)
    assert extrusion.flow(50, 20, 40, "rectangle") == pytest.approx(40000)
    for w, h in [(4, 2), (0.42, 0.2), (10, 5)]:
        assert extrusion.height_from_area(extrusion.bead_area(w, h), w) == pytest.approx(h, rel=1e-9)
    assert extrusion.area_from_e(0.03, 1.75) == pytest.approx(0.03 * math.pi * 1.75 ** 2 / 4)


def test_deposit_volume_of_a_straight_bead():
    st = deposit.PrintStock(np.array([-10.0, -10.0, -1.0]), 0.25, (241, 81, 41))
    st.deposit_segment(np.array([0.0, 0.0, 4.0]), np.array([40.0, 0.0, 4.0]), 4.0, 2.0, 0.0, 1.0)
    want = extrusion.bead_area(4, 2) * 40 + math.pi * 2 ** 2 * 2 * 0.75   # body plus the round ends (approx.)
    assert st.volume_mm3() == pytest.approx(want, rel=0.08)
    assert np.isfinite(st.t).sum() > 0 and float(np.nanmin(np.where(np.isfinite(st.t), st.t, np.nan))) >= 0


# ---------------------------------------------------------------- buildability
def _schedule(n, h_mm, layer_s, R=0.20, w=0.055):
    sec = buildability.section([np.c_[R * 1000 * np.cos(a), R * 1000 * np.sin(a)]
                                for a in [np.linspace(0, 2 * math.pi, 65)]], w * 1000)
    return [dict(sec, t_start_s=k * layer_s, t_end_s=(k + 1) * layer_s, height_mm=h_mm, roundness=0.0)
            for k in range(n)]


def test_concrete_collapse_layer_by_hand():
    p = materials.concrete_prior("default")
    b = buildability.check(_schedule(40, 15, 20.0), "concrete", "default")
    n = b.first_collapse
    # by hand: rho g n h > fc0 + dfc * age(min), age = n x 20.0 s
    f = lambda k: p["rho_kg_m3"] * 9.81 * k * 0.015 - (p["fc0_Pa"] + p["dfc_dt_Pa_per_min"] * k * 20.0 / 60)  # noqa
    assert f(n) > 0 and f(n - 1) <= 0
    assert n == 18                                          # EXAMPLE constants; pinned to the hand-computed layer
    assert "10.1007/s00170-019-03844-6" in b.sources["E(t), fc(t), phi"]


def test_earth_uses_sourced_rows_and_clay_is_skipped():
    b = buildability.check(_schedule(100, 5, 30), "earth_cob")
    tau = materials.value("earth_cob", "yield_stress_fresh")["value"]
    rho = materials.value("earth_cob", "density_fresh")["value"]
    H = math.sqrt(3) * tau / (rho * 9.81)
    assert b.rows[b.first_collapse - 1].H_m > H >= b.rows[b.first_collapse - 2].H_m
    c = buildability.check(_schedule(10, 5, 30), "clay")
    assert not c.rows and "SKIPPED" in c.notes[0]


def test_bingham_hose_pressure_matches_flow():
    dP = buildability.dp_for_flow(3.0e-5, 0.03, 8.0, 630.0, 7.5)
    assert buildability.q_bingham_pipe(dP, 0.03, 8.0, 630.0, 7.5) == pytest.approx(3.0e-5, rel=1e-5)


# ---------------------------------------------------------------- cell I/O extruder
def _io(controller, flow):
    return cell_io.from_dict({"controller": controller, "extruder": {"start": [{"do": 1, "value": True}],
                                                                     "stop": [{"do": 1, "value": False}],
                                                                     "flow": flow}})


def test_cell_io_extruder_flow_commands():
    io = _io("urscript", {"kind": "analog", "port": 0, "volts_per_mm3_s": 0.02, "full_scale_volts": 10.0})
    assert io.flow_ops(250.0) == [("ao", 0, pytest.approx(0.5))]
    pr = cell_io.Process(io)
    ops = pr.ops("extruder", {"on": True, "flow": 250.0})
    assert ("do", 1, True) in ops and pr.still_on() == ["extruder"]
    assert pr.ops("extruder", {"on": False}) == [("do", 1, False)]
    with pytest.raises(cell_io.CellIOError):
        _io("urscript", {"kind": "axis", "per_mm3": 1.0})
    io = _io("krl", {"kind": "register", "register": "EXT_FLOW", "per_mm3_s": 0.1, "type": "float"})
    assert io.flow_ops(50.0) == [("register", "EXT_FLOW", pytest.approx(5.0), "float")]


# ---------------------------------------------------------------- studio: steps, posts, read-back
def _session(robot, io_name, spindle, work):
    from lithocam.studio import api
    s = api.Session(robot)
    # the extruder's sizes and mass entered as a user would (cell setup: EXAMPLE spindle sizes block a machine post,
    # owner decision 2026-12-06), the preset's numbers labelled a TEST fixture; the KR120 load diagram also needs the
    # centre of gravity (none is stated for the preset): a TEST fixture value, mid body on the flange axis
    from cable_example import FIXTURE_NOTE
    from lithocam.studio import spindles
    d = dict(spindles.to_dict(spindles.preset(spindle)), source=FIXTURE_NOTE)
    if robot == "kr120":
        d["cog_mm"] = [0.0, 0.0, float(d["plate_thickness"]) + float(d["body_length"]) / 2.0]
        # the KUKA controller generation (no default, owner): a TEST fixture choice
        s.set_generation("KR C4", note=FIXTURE_NOTE)
    s.station.spindle = d
    s.station.cell_io = str(Path(__file__).resolve().parents[2] / "examples" / "data" / io_name)
    s.set_work_frame(work)
    return example_cable(s)


@needs_core
def test_print_spiral_ur10e_posts_analog_flow_and_reads_back(tmp_path):
    from lithocam.studio import print_ops
    stl = tmp_path / "c.stl"
    geom.write_stl(stl, geom.cylinder_mesh(30, 6, 32))
    s = _session("ur10e", "print_ur10e_pellet_io.json", "ur10e_pellet_extruder", [0.6, 0.0, 0.0])
    s.load_part(str(stl))
    s.program("P").add("print_spiral", height=2.0, speed=20.0, temperature=200.0, material_source="test",
                       check_samples=5)
    r = s.simulate("P")
    assert r.ok, r.errors
    res = print_ops.results(r.expansion)[0]
    assert res.layers == 3 and res.unreachable == 0
    assert res.flow_mm3_s == pytest.approx(extrusion.bead_area(4, 2) * 20)
    txt = s.post("P", collisions=False, allow_no_collisions=True)                                       # the joint read-back gate runs inside
    assert "set_standard_analog_out(0, {:.4f})".format(res.flow_mm3_s * 0.02 / 10) in txt
    assert "movep(" in txt and "set_payload(6.000)" in txt


@needs_core
def test_print_kr120_extruder_axis_e2_reads_back(tmp_path):
    stl = tmp_path / "c.stl"
    geom.write_stl(stl, geom.cylinder_mesh(80, 15, 32))
    s = _session("kr120", "print_kr120_clay_io.json", "kr120_clay_extruder", [1.6, 0.0, 0.3])
    s.load_part(str(stl))
    s.program("P").add("print_spiral", material="earth_cob", height=5.0, speed=50.0, check_samples=5)
    r = s.simulate("P")              # positioner fix 5: E2 carries the extruder only where the station declares it
    assert not r.ok and any("does not declare E2 the extruder" in e and "Station.axes.e2" in e for e in r.errors), r.errors
    s.station.axes = {"e2": "extruder"}
    r = s.simulate("P")
    assert r.ok, r.errors
    # the extruder's stated centre of gravity is on its tool record (2026-12-07: it was dropped, and the KR120 load
    # diagram refused the program as "cannot be checked")
    trec = [x.data for x in r.expansion.records if x.kind == "tool"]
    assert trec and all(t["cog_case"] == "stated" and t["cog"] == [0.0, 0.0, 235.0] and t["mass"] == 35.0
                        for t in trec), trec
    txt = s.post("P", collisions=False, allow_no_collisions=True)
    recs = [x for x in r.expansion.records if x.kind in ("movej", "movel")]
    want = [x.data.get("e2") for x in recs]
    got = post.external_axes(txt, "krl", "E2")
    assert len(got) == len(want)
    assert all((g is None) == (w is None) and (g is None or abs(g - w) < 1e-3) for g, w in zip(got, want))
    assert max(v for v in want if v is not None) > 0


@needs_core
def test_save_run_writes_the_program_only_after_both_read_backs_pass(tmp_path, monkeypatch):
    """Audit 2026-12-05 round 4: save_run (examples/print_*.py) wrote <name>.script before its joint read-back and
    left it on FAIL, and a refused post left the program of an earlier run. The earlier program is removed first and
    a new one is written (studio.progwrite) only when the read-backs PASS."""
    from lithocam.printing import render
    for k in ("layer_plot", "part_plot"):           # the documentation plots (matplotlib) are not under test
        monkeypatch.setattr(render, k, lambda *a, **kw: "")
    stl = tmp_path / "c.stl"
    geom.write_stl(stl, geom.cylinder_mesh(30, 6, 32))
    s = _session("ur10e", "print_ur10e_pellet_io.json", "ur10e_pellet_extruder", [0.6, 0.0, 0.0])
    s.load_part(str(stl))
    s.program("P").add("print_spiral", height=2.0, speed=20.0, temperature=200.0, material_source="test",
                       check_samples=5)
    out = tmp_path / "out"
    out.mkdir()
    prog = out / ("run" + post.EXTENSIONS["urscript"])
    from lithocam.studio import progwrite

    def full(path, data):
        raise OSError(28, "No space left on device")
    def crash(*a, **kw):
        raise ZeroDivisionError("zd")
    real_ur = post.WRITERS["urscript"]

    def extra_do(recs, opt):        # a writer fault: a second run of the same writer agrees with it
        return real_ur(recs, opt).replace("\n  movej(", "\n  set_standard_digital_out(7, True)\n  movej(", 1)
    real_files = post.write_files
    # audit ursim_round4_audit.md (round 5): save_run posts through program.write_checked (it skipped the URScript
    # grammar, I/O, motion settings and statement read-backs)
    for mod, k, f, why in ((post, "joint_targets", lambda *a, **kw: [], "joint targets do not read back equal"),
                           (post, "write", lambda *a, **kw: [][1], "list index out of range"),
                           (progwrite, "_put", full, "No space left on device"),
                           (s, "simulate", crash, "ZeroDivisionError: zd"),     # audit round 5: raw from save_run
                           (post.WRITERS, "urscript", extra_do, "posted I/O does not read back equal"),
                           (post, "write_files", lambda *a, **kw: [t.replace("v=0.0200", "v=0.0400")
                                                                   for t in real_files(*a, **kw)],
                            "motion settings do not read back equal"),
                           (post, "write_files", lambda *a, **kw: [t.replace("\n  # ", "\n  # edited ", 1)
                                                                   for t in real_files(*a, **kw)],
                            "not the writer's"),
                           (post, "write_files", lambda *a, **kw: [t + "  powerdown()\n" for t in real_files(*a, **kw)],
                            "not lithocam's URScript")):
        prog.write_text("older program\n", encoding="utf-8")
        with pytest.MonkeyPatch.context() as mp:
            if isinstance(mod, dict):
                mp.setitem(mod, k, f)
            else:
                mp.setattr(mod, k, f)
            info = render.save_run(s, "P", out, "run", frames_n=0)
        assert why in info["post"]["refused"] and not prog.exists(), info["post"]
    info = render.save_run(s, "P", out, "run", frames_n=0)
    assert info["post"]["joint_read_back"] == "PASS" and "refused" not in info["post"], info["post"]
    assert {"URScript grammar", "I/O", "motion settings", "statements"} <= {
        ln.split(":")[0] for ln in info["post"]["readback"]}, info["post"]["readback"]
    assert info["post"]["file"] == str(prog) and "movep(" in prog.read_text(encoding="utf-8")
    assert sorted(p.name for p in out.iterdir() if p.name.startswith(".lithocam_write_")) == []
    # audit round 5 (N15): an E2 read-back FAIL alone refuses too. On the KR120 extruder station (E2 declared the
    # extruder): since positioner fix 5 the gate refuses E2 values on the UR station before any read-back (no E2 role
    # declared; URScript writes no external axis), so the UR records given E2 targets no longer reach the E2 read-back
    stl2 = tmp_path / "c2.stl"
    geom.write_stl(stl2, geom.cylinder_mesh(80, 15, 32))
    k = _session("kr120", "print_kr120_clay_io.json", "kr120_clay_extruder", [1.6, 0.0, 0.3])
    k.load_part(str(stl2))
    k.station.axes = {"e2": "extruder"}
    k.program("P").add("print_spiral", material="earth_cob", height=5.0, speed=50.0, check_samples=5)
    kprog = out / ("krun" + post.EXTENSIONS["krl"])
    info = render.save_run(k, "P", out, "krun", frames_n=0)
    assert info["post"].get("joint_read_back") == "PASS" and info["post"].get("e2_read_back") == "PASS", info["post"]
    assert kprog.exists()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(post, "external_axes", lambda *a, **kw: [])
        info = render.save_run(k, "P", out, "krun", frames_n=0)
    assert info["post"].get("joint_read_back") == "PASS" and info["post"].get("e2_read_back") == "FAIL", info["post"]
    assert "read-back FAIL (e2_read_back)" in info["post"]["refused"] and not kprog.exists()


@needs_core
def test_print_requires_temperature_for_plastic(tmp_path):
    stl = tmp_path / "c.stl"
    geom.write_stl(stl, geom.cylinder_mesh(30, 4, 24))
    s = _session("ur10e", "print_ur10e_pellet_io.json", "ur10e_pellet_extruder", [0.6, 0.0, 0.0])
    s.load_part(str(stl))
    s.program("P").add("print_planar", height=2.0, speed=20.0, perimeters=1, infill="none", deposit=False)
    r = s.simulate("P")
    assert any("barrel temperature" in e for e in r.errors)
