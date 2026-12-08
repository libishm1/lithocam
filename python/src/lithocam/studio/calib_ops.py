# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Cell calibration steps for the studio (docs/CALIBRATION.md): the tool centre point from pin touches, the work
frame from probed points, and scan poses around the part for scan comparison.

Each step works in two ways. Without measurements it posts the motion that collects them: approach poses with an
operator stop at each (the operator jogs the last millimetres and reads the pose on the pendant). With measurements
pasted into the step it fits the result (lithocam.calib) and writes it to the log and as a program comment; the
studio does not change the station by itself (api Session.calibrate_tcp / calibrate_work_frame apply it).

Probed and flange poses are read on the controller, so by default they are in the controller base frame, which on
the UR10e is turned 180 degrees about z from the studio's base_link (program.CONTROLLER_BASE). Pose text is
"x, y, z, rx, ry, rz" per pose, mm and a rotation vector in radians (as the UR pendant shows it), poses separated
by ";". Point text is "x, y, z; x, y, z; ..." in mm.

The joints of the posted poses are chosen inside the cell's cable allowance (studio.wrist_poses, 2026-11-28): the IK
branch, the whole turn of the wrist axes and the spin about the tool axis per pose, and for the pin poses the order
of the visit. A pin pose or a probe point that is not posted is always an error that names it and its cause:
CABLE_ALLOWANCE (no solution inside the allowance, or no joint move into one that stays inside it), POSE_UNREACHABLE
(no solution inside the joint limits) or POSE_COLLISION (every solution collides at the pose). Fewer pin poses or
probe points than the fit needs is CAL_TOO_FEW. A scan view out of reach or colliding is left out and counted (the
step's contract: a ring around a part always has such views); a scan view the cable allowance refuses is an error.
The table stays where it is: the pin and the probed points must not move in the robot base.

Table angle. The pin, the probe points and the part of the scan views are given in the station's work frame, which is
the frame with the table at 0 deg (Station.work_frame; Session.calibrate_work_frame sets that frame from the fit).
With the table at another angle (a setup step before) those points are elsewhere in the robot base, and a frame
fitted there would be off by the table angle. The steps do not guess: a step that would post motion with the table
not at 0 deg is refused (TABLE_ANGLE).

Inputs (CAL_INPUT, checked before anything is planned; nothing is corrected silently): every number finite and no
bool; cal_tcp poses an integer of 4 or more, tilt over 0 and under 90 deg, standoff over 0 (the stop is short of
the pin; the operator jogs the rest); cal_frame standoff over 0; cal_scan standoff over 0, every ring elevation over
-90 and under 90 deg and one or more of them, per_ring an integer of 1 or more, sector over 0 and at most 360 deg,
clearance 0 or more, dwell 0 or more or -1 (operator stop); pin, nominal, probed, flange poses and sensor frame
finite numbers.

Collision scene. With a collision backend the step selects the tool mode as the machining steps do
(CellBackend.set_tool_mode, the part placed at the table angle): the bow saw for a wire tool, else the spindle with
the mounted cutter. The tool is the one in force at the step, else the first tool a step of the program names (what
the studio mounts, app._first_tool). No collision pair is switched off for the calibration.
"""
from __future__ import annotations

import math
from typing import List, Optional

import numpy as np

from .. import post

IDS = ("cal_tcp", "cal_frame", "cal_scan")


def calib_steps(StepSpec) -> List[object]:
    return [
        StepSpec("cal_tcp", "Calibrate TCP (pin, 4-point / sphere)", "Setup", "TCP", "done",
                 params=(("pin", "Pin", "text", "", "x,y,z mm, work frame (empty = stock top centre)"),
                         ("poses", "Poses", "int", 4, "4 or more"),
                         ("tilt", "Tilt", "float", 25.0, "deg from vertical"),
                         ("standoff", "Stop above the pin", "float", 10.0, "mm along the tool axis"),
                         ("flange_poses", "Measured flange poses", "text", "",
                          "x,y,z,rx,ry,rz; ... mm and rad, read with a zero TCP (empty = post the poses)"),
                         ("method", "Method", "choice:pivot|sphere", "pivot", "")),
                 doc="Touch one pin with the tool tip from several orientations; the tip in the flange frame "
                     "follows by least squares (pivot) or a sphere fit (lithocam.calib)."),
        StepSpec("cal_frame", "Work frame from probed points", "Setup", "WF", "done",
                 params=(("nominal", "Points in the work frame", "text", "", "x,y,z; ... mm (e.g. stock corners)"),
                         ("probed", "Probed points", "text", "", "x,y,z; ... mm (empty = post the probe moves)"),
                         ("probed_frame", "Probed in", "choice:controller|studio", "controller",
                          "controller base (pendant) or studio base_link"),
                         ("method", "Fit", "choice:pairs|icp|three", "pairs",
                          "pairs: same order; icp: any order; three: origin, +x, xy"),
                         ("standoff", "Stop above each point", "float", 10.0, "mm along +z of the work frame")),
                 doc="Best-fit work frame (Horn, ICP from 24 starts) with residuals and the similarity scale as a "
                     "probe-tip diagnostic (lithocam.calib)."),
        StepSpec("cal_scan", "Scan poses (ring of views)", "Setup", "Sc", "done",
                 params=(("standoff", "Sensor standoff", "float", 300.0, "mm from the part's bounding sphere"),
                         ("elevations", "Ring elevations", "text", "20, 50", "deg"),
                         ("per_ring", "Views per ring", "int", 8, ""),
                         ("azimuth0", "First view", "float", 180.0, "deg about the work z from +x (180 = robot side)"),
                         ("sector", "Sector", "float", 360.0, "deg covered by each ring"),
                         ("sensor", "Sensor frame", "text", "", "x,y,z mm, roll,pitch,yaw deg in tool0 (empty = the TCP)"),
                         ("clearance", "Clearance", "float", 50.0, "mm from the part box (no collision backend)"),
                         ("dwell", "Capture", "float", 1.0, "s at each view (-1 = operator stop)")),
                 doc="Sensor poses on rings around the part, each solved and collision-checked; unreachable or "
                     "colliding views are left out and counted (lithocam.scanpose)."),
    ]


# ---------------------------------------------------------------- parsing
class CalInputError(ValueError):
    """A parameter of a calibration step that is no usable number (a bool, a string that is no number, NaN, inf, out
    of its range): refused with the typed issue CAL_INPUT, not corrected."""


def number(p, key: str, default, lo=None, hi=None, lo_open: bool = False, hi_open: bool = False,
           integer: bool = False, unit: str = "") -> float:
    """Parameter `key` of a step as a finite number inside its range (lo, hi; open ends excluded), else
    CalInputError. A string that reads as a number is taken (the studio's text fields)."""
    v = p.get(key, default) if isinstance(p, dict) else p
    if isinstance(v, str):
        try:
            v = float(v)
        except ValueError:
            raise CalInputError("{}: {!r} is not a number".format(key, v)) from None
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating)):
        raise CalInputError("{}: {!r} is not a number".format(key, v))
    f = float(v)
    if not math.isfinite(f):
        raise CalInputError("{}: {!r} is not finite".format(key, v))
    if integer and f != int(f):
        raise CalInputError("{}: {!r} is not a whole number".format(key, v))
    low = lo is not None and (f <= lo if lo_open else f < lo)
    high = hi is not None and (f >= hi if hi_open else f > hi)
    if low or high:
        rng = "{} {:g}".format("over" if lo_open else "at least", lo) if lo is not None else ""
        if hi is not None:
            rng += "{}{} {:g}".format(" and " if rng else "", "under" if hi_open else "at most", hi)
        raise CalInputError("{}: {:g}{} is out of range (must be {}{})".format(key, f, unit and " " + unit, rng,
                                                                               unit and " " + unit))
    return f


def scan_inputs(standoff, elevations, per_ring, azimuth0, sector, clearance, dwell=0.0) -> dict:
    """The numbers of a scan (the cal_scan step and Session.scan_poses), checked (CalInputError): standoff and
    clearance in mm, angles in deg, dwell in s."""
    if isinstance(elevations, str):
        elevations = [v for v in elevations.split(",") if v.strip()]
    try:
        els = list(elevations)
    except TypeError:
        raise CalInputError("elevations: {!r} is not a list of angles".format(elevations)) from None
    if not els:
        raise CalInputError("elevations: give one or more ring elevations (deg)")
    dw = number(dwell, "dwell", None, unit="s")
    if dw < 0 and dw != -1:
        raise CalInputError("dwell: {:g} s is out of range (0 or more, or -1 for an operator stop)".format(dw))
    return {"standoff": number(standoff, "standoff", None, 0.0, lo_open=True, unit="mm"),
            "elevations": [number(v, "elevations", None, -90.0, 90.0, True, True, unit="deg") for v in els],
            "per_ring": int(number(per_ring, "per_ring", None, 1, integer=True)),
            "azimuth0": number(azimuth0, "azimuth0", None, unit="deg"),
            "sector": number(sector, "sector", None, 0.0, 360.0, lo_open=True, unit="deg"),
            "clearance": number(clearance, "clearance", None, 0.0, unit="mm"), "dwell": dw}


def parse_rows(text: str, width: int, what: str) -> np.ndarray:
    rows = [r for r in str(text or "").replace("\n", ";").split(";") if r.strip()]
    out = []
    for r in rows:
        try:
            v = [float(x) for x in r.replace("[", "").replace("]", "").replace("p", "").split(",") if x.strip()]
        except ValueError:
            raise CalInputError("{}: {!r} holds something that is no number".format(what, r.strip())) from None
        if len(v) != width:
            raise ValueError("{}: each entry needs {} numbers, got {!r}".format(what, width, r.strip()))
        if not all(math.isfinite(x) for x in v):
            raise CalInputError("{}: {!r} holds a number that is not finite".format(what, r.strip()))
        out.append(v)
    return np.asarray(out, dtype=float).reshape(-1, width)


def pose_from_ur(v) -> np.ndarray:
    """x, y, z (mm) and a rotation vector (rad) -> 4x4 in metres."""
    from ..ursim import _rotvec_matrix
    T = np.eye(4)
    T[:3, :3] = _rotvec_matrix(v[3:6])
    T[:3, 3] = np.asarray(v[:3], float) / 1000
    return T


def _ctrl_base(station) -> np.ndarray:
    from .program import CONTROLLER_BASE
    return CONTROLLER_BASE.get(station.robot, np.eye(4))


def _joint_move(i, label, q, target, add, recs, vj=None, hit=None):
    """A joint move to `target`, sampled at 2 deg. hit(x): the collision check of the cell (None without one); every
    sample of the move is checked with it and a colliding one is marked, so it is shown and never posted."""
    n = max(2, int(np.max(np.abs(target - q)) / math.radians(2)) + 1)
    qs = [q + (target - q) * t for t in np.linspace(0, 1, n)]
    oks = [hit is None or not hit(x) for x in qs]
    sw = getattr(hit, "swept", None)
    if sw is not None:                  # the motion between the samples too (swept; until 2026-12-05 the samples only)
        for k, h in enumerate(sw(np.asarray(qs, float)), start=1):
            oks[k] = oks[k] and not bool(h)
    add(i, label, qs, [False] * n, oks)
    recs.append(post.Rec("movej", {"q": np.asarray(target).tolist(), "vj": vj}))
    return np.asarray(target, dtype=float)


def _spun(T, spins) -> list:
    """The pose T turned about its own z (the tool axis) by each of `spins` (deg)."""
    from ..scanpose import _rot_z
    return [T @ _rot_z(math.radians(sp)) for sp in spins]


def _free(backend):
    """The collision check of a candidate pose (None without a collision backend)."""
    if backend is None or not getattr(backend, "checks_collision", False):
        return None

    def free(x):
        return bool(backend.in_collision(x))

    def swept(Q):                       # the motion between consecutive samples (program._swept_hits)
        from .program import _swept_hits
        return _swept_hits(backend, Q, None, True)    # no continuous check: not proven, marked (fail closed)
    free.swept = swept
    return free


def _error(i, code, text, errors, issues, value=None, limit=None) -> None:
    """An error of the step with its typed issue (program.Issue `code`); every error also goes to `errors`."""
    errors.append(text)
    if issues is not None:
        from .program import Issue
        issues.append(Issue(code, "error", i, text, value, limit))


def _cable_error(i, tag, what, choice, why, errors, issues) -> None:
    """A pose the cable allowance refuses: a CABLE_ALLOWANCE error that names it and says why (why: text, value,
    limit of studio.wrist_poses): no solution inside the allowance, or solutions inside it that no joint move
    reaches without leaving it."""
    from .wrist_poses import NO_MOVE
    if why[0] == NO_MOVE:
        text = "{} has solutions inside {}, but no joint move into one stays inside it: not posted".format(
            what, choice.label())
    else:
        text = "{} has no solution inside {}: {}: not posted".format(what, choice.label(), why[0])
    _error(i, "CABLE_ALLOWANCE", tag + text, errors, issues, why[1], why[2])


def _start_check(i, tag, choice, robot, q, errors, issues) -> None:
    """Joints before the step that are outside the wrist limits themselves are an error with the amount: the start is
    a posted sample of the step's first move, and no first move from it can be inside. The cable check of the
    expansion refuses the same sample when the limit is the cable allowance; this one also holds for the station's
    wrist turn limit, which that check does not read. A limit has no margin: -90.0002 deg is beyond 90 deg."""
    if robot.dof == 6 and choice.cfg is not None and choice.outside(q)[0]:
        why = choice.why(np.asarray(q, float)[None], "the start")
        _error(i, "CABLE_ALLOWANCE", tag + "the joints before the step are outside {}: {}: not posted. The limit is "
                                           "not widened: start the step from joints inside it".format(
                                               choice.label(), why[0]), errors, issues, why[1], why[2])


def _refused(i, tag, what, plan, choice, msgs, errors, issues) -> None:
    """The targets of a pose plan that are not posted, each an error that names the pose and its cause (a step never
    posts fewer poses than asked without one): POSE_UNREACHABLE, POSE_COLLISION, and CABLE_ALLOWANCE for those the
    cable allowance refuses (_cable_error). Then the wrist range of the poses chosen."""
    for k, s in enumerate(plan.status):
        if s == "unreachable":
            _error(i, "POSE_UNREACHABLE", tag + "{} is out of reach (no solution inside the joint limits): not "
                                                "posted".format(what(k)), errors, issues)
        elif s == "collision":
            _error(i, "POSE_COLLISION", tag + "{}: every solution inside the joint and wrist limits collides at the "
                                              "pose: not posted".format(what(k)), errors, issues)
        elif s == "cable":
            _cable_error(i, tag, what(k), choice, (plan.why[k], plan.value[k], plan.limit[k]), errors, issues)
        elif s != "ok":
            _error(i, "ERROR", tag + "{}: not posted ({})".format(what(k), s), errors, issues)
    rng = plan.wrist_range_deg()
    if rng is not None and choice.cfg is not None:
        msgs.append(tag + "wrist chosen inside {}: axis 4 {:+.1f} to {:+.1f} deg, axis 6 {:+.1f} to {:+.1f} deg "
                          "over {} poses".format(choice.label(), *rng["axis4"], *rng["axis6"], plan.reached))


def _stock_top_centre(station) -> np.ndarray:
    s = station.stock or {"xmin": 0, "xmax": 0, "ymin": 0, "ymax": 0, "zmax": 0}
    return np.array([(s["xmin"] + s["xmax"]) / 2, (s["ymin"] + s["ymax"]) / 2, s["zmax"]], dtype=float)


def _to_base(work, P_mm) -> np.ndarray:
    P = np.asarray(P_mm, float).reshape(-1, 3) / 1000
    return P @ work[:3, :3].T + work[:3, 3]


# ---------------------------------------------------------------- the steps
def run(i, st, p, station, robot, backend, q, add, recs, msgs, errors, part=None, issues=None, table_deg=None):
    """Expand one calibration step; returns the joints at its end. `issues`: the expansion's typed issues (a pose the
    cable allowance refuses is added as CABLE_ALLOWANCE; every error also goes to `errors`). table_deg: the table
    angle the step's moves would be made at (None = the cell has no table)."""
    from ..scanpose import look_at
    from . import wrist_poses
    from .program import HOME
    work = station.work_frame()
    home = np.asarray(HOME.get(station.robot, q), dtype=float)
    tag = "step {}: ".format(i + 1)

    def limits():
        """The wrist limits of the cell (its cable allowance) the posted poses are chosen in."""
        return wrist_poses.WristChoice.of_station(station, robot, seeds=[home])

    def table_turned() -> bool:
        """True (with the TABLE_ANGLE error) when the table is not at 0 deg, the angle the step's points are given
        for (the module text): nothing is posted."""
        if table_deg is None or abs(float(table_deg)) <= 1e-6:
            return False
        _error(i, "TABLE_ANGLE", tag + "the table is at {:g} deg: the pin, the probe points and the scan views are "
               "given in the station's work frame, which is the frame with the table at 0 deg (a frame fitted here "
               "would be off by the table angle). Put a setup step with yaw 0 before this step: not posted".format(
                   float(table_deg)), errors, issues, float(table_deg), 0.0)
        return True

    try:
        if st.kind == "cal_tcp":
            meas = parse_rows(p.get("flange_poses", ""), 6, "flange poses")
            if len(meas):
                from .. import calib
                F = np.array([pose_from_ur(v) for v in meas])
                F[:, :3, 3] *= 1000                                     # back to mm for the fit
                fit = (calib.tcp_sphere if p.get("method") == "sphere" else calib.tcp_pivot)(F)
                txt = "TCP ({}, {} poses): x {:.3f}, y {:.3f}, z {:.3f} mm in the flange frame; rms {:.3f} mm, " \
                      "max {:.3f} mm".format(fit.method, len(F), *fit.tcp, fit.rmse, fit.max_error)
                msgs.append(tag + txt)
                recs.append(post.Rec("comment", {"text": txt}))
                return q
            if np.allclose(robot.tcp_offset, np.eye(4)):
                msgs.append(tag + "no tool TCP set: the poses put the flange on the pin; set an estimate first")
            pin_mm = parse_rows(p.get("pin", ""), 3, "pin") if str(p.get("pin", "")).strip() else \
                _stock_top_centre(station)[None]
            if len(pin_mm) != 1:
                raise CalInputError("pin: one point x,y,z (got {})".format(len(pin_mm)))
            pin = _to_base(work, pin_mm)[0]
            n = int(number(p, "poses", 4, 4, integer=True))
            tilt = math.radians(number(p, "tilt", 25.0, 0.0, 90.0, True, True, unit="deg"))
            so = number(p, "standoff", 10.0, 0.0, lo_open=True, unit="mm") / 1000
            if table_turned():
                return q
            els, targets = [], []
            for k in range(n):
                el = 0.0 if k == 0 else (tilt if k % 2 else 0.6 * tilt)     # mixed tilts: the sphere fit needs them
                az = 2 * math.pi * (k - 1) / max(1, n - 1)
                up = np.array([math.sin(el) * math.cos(az), math.sin(el) * math.sin(az), math.cos(el)])
                up = work[:3, :3] @ up
                els.append(math.degrees(el))
                # the tip touches a point: the spin about the tool axis is free
                targets.append(_spun(look_at(pin + up * so, pin), (0, 90, 180, 270, 45, 135, 225, 315)))
            # the fit does not depend on the order of the touches: the poses are visited in the order of least travel
            choice = limits()
            _start_check(i, tag, choice, robot, q, errors, issues)
            plan = wrist_poses.plan(choice, robot, targets, q, order_free=True, collides=_free(backend))
            _refused(i, tag, lambda k: "pin pose {} (tilt {:.0f} deg)".format(k + 1, els[k]), plan, choice, msgs,
                     errors, issues)
            for k in plan.order:
                q = _joint_move(i, "TCP pose {}".format(k + 1), q, plan.joints[k], add, recs, hit=_free(backend))
                recs.append(post.Rec("pause", {"seconds": -1, "text": "TCP pose {}: jog the tip onto the pin, read "
                                                                      "the flange pose (zero TCP), then continue"
                                                                      .format(k + 1)}))
            msgs.append(tag + "TCP calibration: {} of {} pin poses posted, {:g} mm above the pin{}".format(
                plan.reached, n, so * 1000, "" if plan.order == sorted(plan.order) else
                "; visited in the order " + ", ".join(str(k + 1) for k in plan.order)))
            if plan.reached < 4:
                _error(i, "CAL_TOO_FEW", tag + "fewer than 4 reachable pin poses: move the pin or lower the tilt",
                       errors, issues, float(plan.reached), 4.0)
            return q
        if st.kind == "cal_frame":
            from .. import calib
            nominal = parse_rows(p.get("nominal", ""), 3, "nominal points")
            probed = parse_rows(p.get("probed", ""), 3, "probed points")
            method = str(p.get("method", "pairs"))
            if len(probed):
                if p.get("probed_frame", "controller") == "controller":
                    B = np.linalg.inv(_ctrl_base(station))
                    probed = probed @ B[:3, :3].T + B[:3, 3] * 1000
                fit = calib.work_frame_from_points(nominal, probed, method)
                from .kinematics import matrix_rpy
                xyz = fit.T[:3, 3] / 1000
                rpy = [math.degrees(a) for a in matrix_rpy(fit.T[:3, :3])]
                txt = ("work frame ({}, {} points): x {:.4f}, y {:.4f}, z {:.4f} m, rpy {:.3f}, {:.3f}, {:.3f} deg "
                       "in the studio base frame; rms {:.3f} mm, max {:.3f} mm, similarity scale {:.5f}").format(
                    method, len(probed), *xyz, *rpy, fit.rigid.rmse, fit.rigid.max_error, fit.scale)
                msgs.append(tag + txt)
                if abs(fit.scale - 1) > 1e-3:
                    msgs.append(tag + "the similarity scale is {:.4f}: check the probe-tip radius compensation"
                                .format(fit.scale))
                recs.append(post.Rec("comment", {"text": txt}))
                return q
            if not len(nominal):
                errors.append(tag + "give the nominal points (work frame, mm) to probe")
                return q
            # the points the fit will need (lithocam.calib): 3 or more that are not on one line, exactly 3 for
            # "three". Fewer is an error here, before anything is probed
            if method == "three" and len(nominal) != 3:
                _error(i, "CAL_TOO_FEW", tag + "method 'three' probes exactly 3 points (the origin, a point on +x, a "
                                               "point in the xy plane); got {}".format(len(nominal)), errors, issues,
                       float(len(nominal)), 3.0)
                return q
            if len(nominal) < 3:
                _error(i, "CAL_TOO_FEW", tag + "a work frame needs 3 or more points that are not on one line; got {}"
                       .format(len(nominal)), errors, issues, float(len(nominal)), 3.0)
                return q
            try:
                calib._check_spread(nominal, "nominal points")
            except ValueError as e:
                _error(i, "CAL_DEGENERATE", tag + str(e), errors, issues)
                return q
            so = number(p, "standoff", 10.0, 0.0, lo_open=True, unit="mm")
            if table_turned():
                return q
            targets = []
            for P in _to_base(work, nominal + np.array([0, 0, so])):
                T = np.eye(4)
                T[:3, :3] = work[:3, :3] @ np.diag([1.0, -1.0, -1.0])      # tool z down onto the work xy plane
                T[:3, 3] = P
                targets.append(_spun(T, (0, 90, 180, 270)))
            # the points are probed in the order given (the fits "pairs" and "three" read them in it)
            choice = limits()
            _start_check(i, tag, choice, robot, q, errors, issues)
            plan = wrist_poses.plan(choice, robot, targets, q, order_free=False, collides=_free(backend))
            _refused(i, tag, lambda k: "probe point {}".format(k + 1), plan, choice, msgs, errors, issues)
            for k in plan.order:
                q = _joint_move(i, "probe {}".format(k + 1), q, plan.joints[k], add, recs, hit=_free(backend))
                recs.append(post.Rec("pause", {"seconds": -1, "text": "Probe point {}: jog the tip onto it, read the "
                                                                      "TCP position, then continue".format(k + 1)}))
            msgs.append(tag + "work-frame probing: {} of {} points posted, {:g} mm above each".format(
                plan.reached, len(nominal), so))
            if plan.reached < 3:
                _error(i, "CAL_TOO_FEW", tag + "fewer than 3 probe points posted: the work frame needs 3 that are not "
                                               "on one line", errors, issues, float(plan.reached), 3.0)
            return q
        if st.kind == "cal_scan":
            from .. import scanpose
            sc = scan_inputs(p.get("standoff", 300.0), p.get("elevations", "20, 50"), p.get("per_ring", 8),
                             p.get("azimuth0", 180.0), p.get("sector", 360.0), p.get("clearance", 50.0),
                             p.get("dwell", 1.0))
            if table_turned():
                return q
            if part is not None:
                P = np.asarray(part[0], float).reshape(-1, 3)
            elif station.stock:
                s = station.stock
                P = np.array([[x, y, z] for x in (s["xmin"], s["xmax"]) for y in (s["ymin"], s["ymax"])
                              for z in (s["zmin"], s["zmax"])], float)
            else:
                errors.append(tag + "scan poses need a part or a stock box")
                return q
            Pb = _to_base(work, P)
            c, rad = scanpose.bounding_sphere(Pb)
            # azimuths about the work z: rotate the ring start by the work frame's yaw
            yaw = math.degrees(math.atan2(work[1, 0], work[0, 0]))
            views = scanpose.ring_viewpoints(c, rad, sc["standoff"] / 1000, sc["elevations"], sc["per_ring"],
                                             sc["azimuth0"] + yaw, sc["sector"])
            sensor = None
            if str(p.get("sensor", "")).strip():
                v = parse_rows(p["sensor"], 6, "sensor frame")[0]
                from .kinematics import transform
                sensor = transform(v[:3] / 1000, [math.radians(a) for a in v[3:]])
            chk = backend if backend is not None and getattr(backend, "checks_collision", False) else None
            choice = limits()
            _start_check(i, tag, choice, robot, q, errors, issues)
            plan = scanpose.plan_scan(robot, views, sensor if sensor is not None else robot.tcp_offset, q, [home],
                                      backend=chk, part_box=(Pb.min(axis=0), Pb.max(axis=0)),
                                      clearance=sc["clearance"] / 1000, wrist=choice)
            for k, s in enumerate(plan.status):
                if s == "cable":
                    _cable_error(i, tag, "scan view {}".format(k + 1), choice, plan.why[k], errors, issues)
            dwell = sc["dwell"]
            for k, (qt, s) in enumerate(zip(plan.joints, plan.status)):
                if s != "ok":
                    continue
                q = _joint_move(i, "scan view {}".format(k + 1), q, qt, add, recs, hit=_free(backend))
                recs.append(post.Rec("pause", {"seconds": -1, "text": "Scan view {}: capture, then continue".format(
                    k + 1)}) if dwell < 0 else post.Rec("dwell", {"seconds": dwell}))
            sm = plan.summary()
            msgs.append(tag + "scan poses: {reached} of {viewpoints} views reached ({unreachable} out of reach, "
                              "{collision} colliding, {cable} outside the cable allowance); ".format(**sm) +
                        ("collisions checked by the backend" if chk is not None else
                         "collisions checked against the part box and the floor only"))
            if not plan.reached:
                errors.append(tag + "no scan view is reachable: move the part, raise the standoff or narrow the sector")
            return q
    except CalInputError as e:
        _error(i, "CAL_INPUT", tag + str(e) + ": not posted", errors, issues)
    except ValueError as e:
        errors.append(tag + str(e))
    return q


def collision_scene(tools, proc_tool, programs, backend, work, yaw: float) -> str:
    """The collision scene of a calibration step or a scan, set the way the machining steps set theirs (the module
    text): the tool mode of the tool in force and the part at the table angle. proc_tool: the id of the tool mounted
    by the steps before (None = none yet); programs: where the first named tool is looked for then. Returns what was
    selected ("" without a collision backend)."""
    if backend is None or not getattr(backend, "checks_collision", False):
        return ""
    from .program import _cl_backend_state, is_wire_tool
    tid = proc_tool if proc_tool in tools else next(
        (s.params.get("tool") for pr in programs for s in pr.steps if s.params.get("tool") in tools), None)
    if tid is not None and is_wire_tool(tools[tid]):
        if hasattr(backend, "set_tool_mode"):
            backend.set_tool_mode("wire")
        if hasattr(backend, "place_part"):
            backend.place_part(work, yaw)
        return "the bow saw (wire tool {})".format(tid)
    _cl_backend_state(backend, work, yaw)
    return "the spindle ({})".format("tool {}".format(tid) if tid is not None else "no tool named by the program")
