# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Studio step print_trim: trim the part of the previous print step after a cure time, with a taut wire (a level cut
through the part) or a ball-end tool (a skim of the outer face), and check the green-state window first
(lithocam.printing.trimming; docs/PRINTING.md, "Trimming after printing").

The step rebuilds the print stock of the previous print step (lithocam.printing.deposit.PrintStock, from its robot
trace and bead), reads the age of the material the tool meets at the cut time (print end + cure time), and checks the
window bounds with their sources. Outside the window it refuses the program (window = refuse: posting is blocked) or
warns (window = warn). It then posts a tool-change pause, a dwell for the cure time and the cutting moves, and clears
the cut material from the stock. Simulation only: the wire bow and the ball-end tool are not presets of the cell; the
TCP is the wire's midpoint or the ball centre at `tcp_z` mm along the flange axis.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from .. import post

PARAMS = (
    ("tool", "Trimming tool", "choice:wire|ball", "wire", "taut wire (level cut) or ball-end (skim of the outer face)"),
    ("cure_min", "Cure time", "float", 0.0, "min after the print ends (the wait before the cut)"),
    ("window", "Outside the window", "choice:refuse|warn", "refuse", "refuse the program or warn"),
    ("material", "Material", "choice:concrete|earth_cob|clay", "concrete", "as on the print step"),
    ("mix", "Concrete mix", "text", "default", "as on the print step (lithocam.printing.materials)"),
    ("build_up", "Build-up law", "choice:linear|perrot|refloc", "linear", "as on the print step"),
    ("fc0", "Strength at deposition", "float", 0.0, "Pa, your mix (0 = the sourced law)"),
    ("dfc", "Strength rate", "float", 0.0, "Pa/min, your mix"),
    ("valid_max", "Strength data range", "float", 0.0, "min of age covered by your data (0 = the law's)"),
    ("set_time", "Initial setting time", "float", 0.0, "min, your mix (ASTM C403 / EN 196-3); 0 = unknown"),
    ("mu_p", "Plastic viscosity", "float", 0.0, "Pa s, your mix (0 = the sourced prior)"),
    ("density", "Density", "float", 0.0, "kg/m3 (0 = the sourced value)"),
    ("data_source", "Mix data source", "text", "", "where your values come from"),
    ("SF", "Margin while cutting", "float", 1.5, "self-weight utilisation must stay below 1/SF"),
    ("Bn_min", "Least Bingham number", "float", 1.0, "plastic (not viscous) cut"),
    ("z_cut", "Wire cut height", "float", 0.0, "mm (0 = the middle of the top layer)"),
    ("along", "Wire moves along", "choice:x|y", "x", "work axis"),
    ("wire_d", "Wire diameter", "float", 1.0, "mm"),
    ("wire_span", "Wire span", "float", 0.0, "mm between the bow's clamps (0 = part width + 2 clearances)"),
    ("wire_tension", "Wire tension", "float", 0.0, "N, required for the sag check"),
    ("wire_sag_tol", "Wire sag tolerance", "float", 0.5, "mm"),
    ("wire_speed", "Wire speed", "float", 10.0, "mm/s"),
    ("ball_d", "Ball diameter", "float", 10.0, "mm"),
    ("rpm", "Spindle speed", "float", 0.0, "rpm (0 = a non-rotating scraper)"),
    ("depth", "Skim depth", "float", 3.0, "mm into the outer face"),
    ("chip", "Chip thickness", "float", 0.5, "mm per edge"),
    ("feed", "Feed", "float", 20.0, "mm/s along the face"),
    ("F_max", "Tool force limit", "float", 0.0, "N (0 = not checked)"),
    ("z_from", "Skim from height", "float", 0.0, "mm (0 = the first layer)"),
    ("z_to", "Skim to height", "float", 0.0, "mm (0 = the top layer)"),
    ("clearance", "Clearance", "float", 20.0, "mm around the part"),
    ("tcp_z", "Tool length", "float", 0.0, "mm flange to wire midpoint or ball centre (0 = the station tool)"),
)


def trim_steps(StepSpec) -> list:
    return [StepSpec("print_trim", "Print: trim in the green state (wire or ball-end)", "Printing", "PT", "done", "",
                     PARAMS, doc="Cuts the part of the previous print step after a cure time with a taut wire or a "
                                 "ball-end tool; checks the green-state window (sources in docs/PRINTING.md) and "
                                 "refuses or warns outside it.")]


@dataclass
class TrimResult:
    step: int
    tool: str
    cure_min: float
    t_cut_s: float
    passes: List[Dict[str, object]]
    window: Dict[str, object]
    removed_mm3: float
    remaining_mm3: float
    unreachable: int
    points: int
    total_s: float
    sources: Dict[str, str]
    messages: List[str] = field(default_factory=list)
    trace: Dict[str, object] = field(default_factory=dict)
    stock: object = None

    @property
    def status(self) -> str:
        order = ("no_window", "too_early", "too_late", "inside_unchecked", "inside")
        st = [p["status"] for p in self.passes] or ["inside_unchecked"]
        return min(st, key=order.index)

    def summary(self) -> Dict[str, object]:
        return {"step": self.step, "kind": "print_trim", "tool": self.tool, "cure_min": self.cure_min,
                "status": self.status, "window_after_print_end_min": self.window, "removed_cm3": self.removed_mm3 / 1000,
                "remaining_cm3": self.remaining_mm3 / 1000, "passes": [{k: v for k, v in p.items() if k != "check"}
                                                                     for p in self.passes],
                "unreachable": self.unreachable, "points": self.points, "total_s": self.total_s,
                "deposit": "trimmed: {:.1f} cm3 removed".format(self.removed_mm3 / 1000)}


def _f(p, k, d=0.0):
    v = p.get(k, d)
    return float(v) if v not in (None, "") else float(d)


def _stock_from_print(res, cell: float = 0.0):
    """The print stock of a print step rebuilt from its robot trace and bead (lithocam.printing.deposit)."""
    from ..printing import deposit
    tr = res.trace
    b = res.job.bead
    tip = np.asarray(tr["tip"], float)
    t = np.asarray(tr["t"], float)
    pr = np.array([k == "print" for k in tr["kind"]])
    cell = cell or max(min(b.width, b.height) / 2, 0.05)
    ext = tip.max(0) - tip.min(0) + 2 * b.width
    while np.prod(np.ceil(ext / cell) + 1) > 2.5e7:
        cell *= 1.25
    stock = deposit.PrintStock.around(tip, cell, b.width)
    for k in np.where(pr)[0]:
        if k > 0:
            stock.deposit_segment(tip[k - 1], tip[k], b.width, b.height, t[k - 1], t[k], b.shape)
    return stock


def _merge(young, old):
    """Lower bounds judged on the youngest material the tool meets, upper bounds on the oldest."""
    from ..printing.trimming import WindowCheck
    V = [v for v in young.verdicts if v.bound == "lower"] + [v for v in old.verdicts if v.bound == "upper"]
    return WindowCheck(young.age_cut_min, old.age_base_min, old.tau_y_Pa, old.force_N, V)


def run(i, st, p, station, robot, backend, q, add, recs, msgs, errors, proc, part, ops_log, motion_hits=None):
    """Expand one print_trim step (called through print_ops.run). Returns the joints at the end. `motion_hits(Q)`: the
    expansion's collision check of a motion (program.motion_hits: samples, the motion between them, the guards)."""
    from ..printing import buildability, trimming
    from .program import solve_start, tool_pose
    prev = [o for o in ops_log if isinstance(o, dict) and hasattr(o.get("result"), "trace")]
    if not prev:
        errors.append("step {}: print_trim needs a print step before it".format(i + 1))
        return q
    res = prev[-1]["result"]
    job, b = res.job, res.job.bead
    tool_kind = str(p.get("tool") or "wire")
    cure = _f(p, "cure_min")
    refuse = str(p.get("window") or "refuse") == "refuse"
    mat = str(p.get("material") or "concrete")
    tr = res.trace
    tt = np.asarray(tr["t"], float)
    pr = np.array([k == "print" for k in tr["kind"]])
    if not pr.any():
        errors.append("step {}: the print step has no printed moves".format(i + 1))
        return q
    t_first, t_end = float(tt[pr].min()), float(tt[pr].max())
    t_cut = t_end + 60.0 * cure
    stock = _stock_from_print(res)
    tip = np.asarray(tr["tip"], float)
    z_top = float(tip[pr][:, 2].max())
    height_m = (z_top - float(tip[pr][:, 2].min()) + b.height) / 1000.0
    law = trimming.green_law(mat, str(p.get("mix") or "default"), buildability.law(str(p.get("build_up") or "linear")),
                             _f(p, "fc0"), _f(p, "dfc"), _f(p, "valid_max"), _f(p, "set_time"), _f(p, "mu_p"),
                             _f(p, "density"), 0.0, str(p.get("data_source") or ""))
    clear = _f(p, "clearance", 20.0) or 20.0
    SF, Bn_min = _f(p, "SF", 1.5) or 1.5, _f(p, "Bn_min", 1.0)
    W = station.work_frame()
    moves = []                         # (kind, point mm, spin rad, speed mm/s)
    passes = []
    removed = 0.0
    rpm = 0.0
    if tool_kind == "wire":
        z_cut = _f(p, "z_cut") or (z_top - b.height / 2.0)
        try:
            a, bb, wdir, width, contact = trimming.wire_level_cut(stock, z_cut, clear, str(p.get("along") or "x"))
        except ValueError as e:
            errors.append("step {}: print_trim: {}".format(i + 1, e))
            return q
        span = _f(p, "wire_span") or width + 2 * clear
        if span < width + 2 * clear - 1e-6:
            errors.append("step {}: the wire span {:.0f} mm is shorter than the part ({:.0f} mm) plus clearances".format(
                i + 1, span, width))
        tool = trimming.WireTool(_f(p, "wire_d", 1.0) or 1.0, span, _f(p, "wire_tension"), _f(p, "wire_speed", 10.0)
                                 or 10.0, _f(p, "wire_sag_tol", 0.5) or 0.5)
        v = tool.speed_mm_s
        spin = math.atan2(wdir[1], wdir[0])
        line = np.linspace(a, bb, max(2, int(np.linalg.norm(bb - a) / 10.0) + 1))
        moves += [("travel", a + [0, 0, clear], spin, 0.0), ("travel", a, spin, 0.0)]
        moves += [("cut", P, spin, v) for P in line[1:]]
        moves += [("travel", bb + [0, 0, clear], spin, 0.0)]
        groups = [(line, t_cut, "wire level cut at z {:.1f} mm, contact {:.0f} mm".format(z_cut, contact), contact)]
    else:
        tool = trimming.BallTool(_f(p, "ball_d", 10.0) or 10.0, _f(p, "rpm"), _f(p, "depth", 3.0) or 3.0,
                                 _f(p, "chip", 0.5) or 0.5, _f(p, "feed", 20.0) or 20.0, _f(p, "F_max"))
        rpm = tool.rpm
        v = tool.feed_mm_s
        lay_xy = [[pth.points[:, :2] for pth in L.paths] for L in job.layers]
        lay_z = [max((float(pth.points[:, 2].max()) for pth in L.paths), default=L.z) for L in job.layers]
        zf = _f(p, "z_from") or min(lay_z)
        zt = _f(p, "z_to") or max(lay_z)
        loops = trimming.skim_paths(lay_xy, lay_z, b.width, tool.depth_mm, tool.d_mm, zf, zt)
        if not loops:
            errors.append("step {}: print_trim: no layer to skim between {:.0f} and {:.0f} mm".format(i + 1, zf, zt))
            return q
        groups = []
        t_acc = t_cut
        for z, L in sorted(loops, key=lambda x: -x[0]):           # top down, so the ball never plunges into material
            c = L[:, :2].mean(0)
            out = L[0, :2] - c
            out = out / max(np.linalg.norm(out), 1e-9)
            p_out = L[0] + np.r_[out * (tool.depth_mm + clear), 0.0]
            moves += [("travel", p_out + [0, 0, clear], 0.0, 0.0), ("travel", p_out, 0.0, 0.0), ("cut", L[0], 0.0, v)]
            moves += [("cut", P, 0.0, v) for P in L[1:]] + [("cut", L[0], 0.0, v), ("travel", p_out, 0.0, 0.0)]
            groups.append((L, t_acc, "ball-end skim {:.1f} mm at z {:.1f} mm".format(tool.depth_mm, z), 0.0))
            t_acc += float(np.linalg.norm(np.diff(L, axis=0), axis=1).sum()) / v
        moves.append(("travel", moves[-1][1] + [0, 0, clear], 0.0, 0.0))
    # ---- the green-state window, per pass
    win = {"from_min": None, "to_min": None}
    if law is None:
        txt = "no strength law for '{}': give fc0, dfc, valid_max and density from your mix data".format(mat)
        (errors if refuse else msgs).append("step {}: green-state window not checked: {}".format(i + 1, txt))
    else:
        rad = (tool.d_mm / 2.0 if tool_kind == "ball" else tool.d_mm) + stock.cell
        for pts, tc, label, contact in groups:
            young, old = trimming.ages_near(stock, tc, pts, rad + (tool.depth_mm if tool_kind == "ball" else 0.0))
            if young is None:
                passes.append({"label": label, "status": "no_material", "t_cut_s": tc})
                continue
            age_base = (tc - t_first) / 60.0
            ck = _merge(trimming.check_window(law, tool, young, age_base, height_m, contact, SF, Bn_min),
                        trimming.check_window(law, tool, old, age_base, height_m, contact, SF, Bn_min))
            passes.append({"label": label, "status": ck.status, "age_min": [young, old], "tau_y_Pa": ck.tau_y_Pa,
                           "force_N": ck.force_N, "failed": [v.text for v in ck.failed()],
                           "unchecked": [v.name for v in ck.unchecked()], "t_cut_s": tc, "check": ck})
        g0 = groups[0]
        young0, old0 = trimming.ages_near(stock, t_end, g0[0], 2 * stock.cell + tool.d_mm)
        if young0 is not None:
            win = trimming.window(law, tool, young0, (t_end - t_first) / 60.0, height_m, g0[3], SF, Bn_min)
        unchecked = []
        for ps in passes:
            if ps["status"] in ("too_early", "too_late", "no_window"):
                txt = "step {}: {}: outside the green-state window ({}): {}".format(i + 1, ps["label"], ps["status"],
                                                                                   "; ".join(ps["failed"]))
                (errors if refuse else msgs).append(txt if refuse else "WARNING: " + txt)
            unchecked += [n for n in ps.get("unchecked", []) if n not in unchecked]
        for name in unchecked:
            msgs.append("step {}: WARNING: window bound '{}' not checked (missing input; see docs/PRINTING.md)"
                        .format(i + 1, name))
        msgs.append("step {}: green-state window for this cut: {} to {} min after the print ends (opened by {}, "
                    "closed by {})".format(i + 1, win.get("from_min"), win.get("to_min") or "beyond the scan",
                                           ", ".join(win.get("opened_by") or []) or "-",
                                           ", ".join(win.get("closed_by") or []) or "-"))
        for nte in law.notes:
            msgs.append("step {}: trimming: {}".format(i + 1, nte))
    # ---- the cut on the stock
    v0 = stock.volume_mm3()
    if tool_kind == "wire":
        removed = trimming.remove_above(stock, groups[0][0][0][2], t_cut)
    else:
        removed = trimming.remove_outside(stock, lay_xy, lay_z, b.width, tool.depth_mm, t_acc, zf, zt, b.height)
    # ---- robot
    sp = station.spindle_model()
    tcpz = _f(p, "tcp_z")
    if tcpz > 0:
        T = np.eye(4)
        T[2, 3] = tcpz / 1000.0
        robot.tcp_offset = T
    else:
        robot.tcp_offset = sp.tcp(0.0)
    poses = [tool_pose(W, m[1], [0.0, 0.0, 1.0], m[2]) for m in moves]
    qq, ok0 = solve_start(robot, poses[0], q)
    if not ok0:
        msgs.append("step {}: the start of the trim is out of reach".format(i + 1))
    qs, oks = [], []
    for T in poses:
        qq, ok = robot.solve_pose(T, qq)
        qs.append(qq.copy())
        oks.append(bool(ok))
    # the cell's collision checks on every trim move, cutting and travel: its samples and the motion between them
    # (the same check as the movel step; until 2026-12-05 the trim moves ran none)
    if qs and backend is not None and getattr(backend, "checks_collision", False):
        if motion_hits is not None:
            mh = np.asarray(motion_hits(np.asarray(qs, float)), bool)
        else:
            from .program import _swept_hits
            mh = np.array([bool(backend.in_collision(x)) for x in qs], bool)
            if len(qs) > 1:
                mh[1:] |= _swept_hits(backend, np.asarray(qs, float), None, False)
        if mh.any():
            for k in np.nonzero(mh)[0]:
                oks[int(k)] = False
            errors.append("step {}: print_trim: the trim moves collide with the cell (samples or the motion between "
                          "them) at {} of {} samples: not posted".format(i + 1, int(mh.sum()), len(qs)))
    add(i, st.title(), qs, [m[0] == "cut" for m in moves], oks)
    recs.append(post.Rec("tool", {"id": "trim_" + tool_kind, "tcp": robot.tcp_offset.tolist(), "mass": 0.0,
                                 "upright": tool_kind != "wire"}))   # a ball-end tool: the tool-upright rule
    recs.append(post.Rec("comment", {"text": "trim ({}) {:.0f} min after the print ends; window {}".format(
        tool_kind, cure, "; ".join("{}: {}".format(ps["label"], ps["status"]) for ps in passes) or "not checked")}))
    if law is not None:
        for k, s in law.sources.items():
            recs.append(post.Rec("comment", {"text": "trim source {}: {}".format(k, s)[:240]}))
    recs.append(post.Rec("pause", {"seconds": -1, "text": "Mount the {} (TCP {:.0f} mm)? Continue".format(
        "wire bow" if tool_kind == "wire" else "ball-end tool", tcpz or float(sp.tcp(0.0)[2, 3] * 1000))}))
    if cure > 0:
        recs.append(post.Rec("dwell", {"seconds": 60.0 * cure}))
    t = 0.0
    times = []
    prev_p = None
    cut_mm = travel_mm = 0.0
    rapid = float(station.rapid_speed)
    last_v = None
    for k, (m, qk, T) in enumerate(zip(moves, qs, poses)):
        seg = float(np.linalg.norm(m[1] - prev_p)) if prev_p is not None else 0.0
        if m[0] == "cut":
            t += seg / m[3]
            cut_mm += seg
            if m[3] != last_v:
                recs.append(post.Rec("speed", {"linear": m[3]}))
                last_v = m[3]
            recs.append(post.Rec("movel", {"q": np.asarray(qk).tolist(), "pose": np.asarray(T).tolist(), "cut": True,
                                           "v": m[3], "r": 0.0}))
        else:
            t += seg / rapid if rapid > 0 else 0.0
            travel_mm += seg
            recs.append(post.Rec("movej" if k == 0 else "movel", {"q": np.asarray(qk).tolist(),
                                                                  "pose": np.asarray(T).tolist(), "v": rapid}))
        times.append(t)
        prev_p = m[1]
    unreach = len(oks) - sum(oks)
    if unreach:
        msgs.append("step {}: {} of {} trim points unreachable".format(i + 1, unreach, len(oks)))
    tres = TrimResult(i, tool_kind, cure, t_cut, passes, win, removed, v0 - removed, unreach, len(moves),
                      t + 60.0 * cure, dict(law.sources) if law else {}, [],
                      {"t": np.asarray(times), "kind": [m[0] for m in moves], "tip": np.array([m[1] for m in moves]),
                       "q": np.asarray(qs), "ok": np.asarray(oks), "work": W}, stock)
    msgs.append("step {}: print_trim ({}): {}, removed {:.1f} cm3, {} points, cut {:.0f} mm".format(
        i + 1, tool_kind, tres.status, removed / 1000, len(moves), cut_mm))
    ops_log.append({"step": i, "label": st.title(), "tool": "trim_" + tool_kind, "feed": v * 60.0, "plunge_feed": 0.0,
                    "rpm": rpm, "feed_mm": cut_mm, "rapid_mm": travel_mm, "dwell_s": 60.0 * cure,
                    "seconds": tres.total_s, "points": len(moves), "print": tres.summary(), "trim": tres})
    return qs[-1] if qs else q


def results(expansion) -> List[TrimResult]:
    """The TrimResults of an expansion, in step order."""
    return [o["trim"] for o in getattr(expansion, "ops", []) if isinstance(o, dict) and "trim" in o]
