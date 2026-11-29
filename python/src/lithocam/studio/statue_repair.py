# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Repair ladder of the statue steps (2026-11-22): the smallest local change first.

When a cut sample of a statue pass has no joint solution the arm can follow (statue_ops.solve_e1_cl), or a link end
(the retract after a cut, the entry before one) cannot be placed (statue_ops.fix_link_ends), the sample is not
given up at once. A ladder of local changes is tried, in a fixed order, and the first rung with a passing candidate
is taken:

  follow   the sample as generated, solved from its repaired neighbour (no change of the pose);
  spin     a turn about the tool axis (a rotary tool cuts the same at every spin: the cut is unchanged);
  retreat  link ends only: the lifts along the tool axis that fix_link_ends already tries (before this ladder);
  tilt     ball tools only: a small tilt of the tool about the ball centre (the ball, and so the cut surface, stays
           where it is; the shank, the holder and the spindle move);
  config   cut samples only: another arm configuration (an IK branch far from the neighbour's joints); the pass is
           then split there by statue_ops.split_unfollowed (a retract, a planned link, a new entry);
  table    a small change of the turntable angle (the part-frame pose is unchanged, the arm meets it elsewhere).

A repair of a cut sample is never posted as an isolated jump: it is carried along its run and blended into the
reached cut samples on both sides at the step's own rates (repair_cuts).

Nothing is loosened: a candidate is a proposal that must pass every check the sample would have had to pass
unrepaired (reach, joint limits, the joint step from its neighbour, the straight-line rule, the collision cell at
the sample), and more: the cell at the middle of the joint move from its neighbour, for a tilted ball the checks
of the pass generator (the tool body on the voxel field with the step's margin, the flutes on the exact mesh, the
axis within 75 degrees of the surface normal and the step's largest tilt from vertical), and the posted chord
check of the two moves that meet at the sample. A link end passes statue_ops.fix_link_ends' own check, unchanged.

Among the passing candidates of one rung at one size the choice follows the functional redundancy literature of
robot machining (hard filters first, then the largest worst margin, then the least joint travel): the margin is the
worse of the joint-limit margin (distance to the nearer limit over the range, doubled) and the wrist term
|sin q5| (the determinant of the wrist block of a spherical-wrist arm up to a constant); the travel is the squared
joint step from the neighbour, the first three joints weighted three times the wrist joints. The weights, the
rounding of the margin to 0.01 and every size in DEFAULTS are project choices (assumptions), not values from a
datasheet or a paper; the sizes were searched on the failing samples of the head and fold example
(docs/STATUE_MILLING.md). The ladder is off unless the station asks for it (link_planning "repair_ladder")."""
import math
from typing import Dict, List, Optional

import numpy as np

from .. import statue as S

MAX_NORMAL_DEG = 75.0     # statue.choose_axes: a tool axis within this of the surface normal (its default)
TRAVEL_W = np.array([3.0, 3.0, 3.0, 1.0, 1.0, 1.0])     # assumption: proximal joints weigh more in the travel term
CASES_KEPT = 400          # repaired cases kept per step in the report (the counts are of all)

DEFAULTS: Dict[str, object] = {
    "spin_deg": [5.0, 10.0, 15.0, 22.5, 30.0, 45.0, 60.0, 90.0, 135.0, 180.0],   # assumption (searched)
    "tilt_deg": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0],   # assumption: at most 10 degrees about the ball centre
    "tilt_azimuths": 16,
    "table_deg": [2.5, 5.0, 10.0, 15.0],        # assumption (searched)
    "config": True,
    "config_min_run": 3,      # another configuration is taken only when it recovers at least this many cut samples
    "rungs": ["spin", "tilt", "config", "table"],
    "ends": True,             # the ladder on link ends (fix_link_ends)
    "cuts": True,             # the ladder on cut samples (solve_e1_cl)
    "max_candidates": 1500,   # per sample
    "spin_rate_deg_mm": 5.0,  # assumption: the largest change of a spin repair per mm of travel along a cut
}


def settings(cfg, **step) -> Optional[dict]:
    """The ladder's settings from the station's value (None, False, "off": no ladder; True or "on": DEFAULTS; a
    dict: over the defaults), with the step's own values (`margin`, `tilt_max_deg`, `axis_rate`, `e1_rate`, `feed`
    mm/min, `vmax` rad/s per joint) under "_step"."""
    if cfg is None or cfg is False or (isinstance(cfg, str) and cfg.strip().lower() in ("", "0", "off", "false", "no")):
        return None
    out = dict(DEFAULTS)
    if isinstance(cfg, dict):
        if cfg.get("enabled", True) in (False, 0, "off", "false"):
            return None
        out.update({k: v for k, v in cfg.items() if v is not None})
    out["_step"] = dict(out.get("_step") or {}, **step)
    return out


def margins(robot, q) -> tuple:
    """(joint-limit margin, wrist term) of a configuration: the least distance to a limit over that joint's range
    (0 at a limit, 0.5 at mid-range) and |sin q5| (0 at the wrist singularity of a 6R arm with q4 and q6 in line)."""
    q = np.asarray(q, float)
    lo, hi = np.asarray(robot.lower, float), np.asarray(robot.upper, float)
    lm = float(np.min(np.minimum(q - lo, hi - q) / np.maximum(hi - lo, 1e-9)))
    return lm, (abs(math.sin(float(q[4]))) if len(q) == 6 else 1.0)


def worst_margin(robot, q) -> float:
    lm, w = margins(robot, q)
    return min(2.0 * lm, w)


def travel(q, q0) -> float:
    d = np.asarray(q, float) - np.asarray(q0, float)
    w = TRAVEL_W if len(d) == 6 else np.ones(len(d))
    return float(np.sum(w * d * d))


def pick(robot, cands, q0):
    """The candidate (q first in each tuple) with the largest worst margin (to 0.01), then the least travel."""
    return min(cands, key=lambda c: (-round(worst_margin(robot, c[0]), 2), travel(c[0], q0)))


def _perp(a):
    a = np.asarray(a, float)
    x = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(a, x)
    u /= max(float(np.linalg.norm(u)), 1e-12)
    return u, np.cross(a, u)


def _rot(k, ang):
    """Rotation matrix about the unit vector k by ang (rad)."""
    k = np.asarray(k, float)
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + math.sin(ang) * K + (1.0 - math.cos(ang)) * (K @ K)


def tilted_axes(axis, tilt_deg: float, n_az: int) -> np.ndarray:
    """n_az unit axes at tilt_deg from `axis`, evenly round it."""
    a = np.asarray(axis, float)
    a = a / max(float(np.linalg.norm(a)), 1e-12)
    u, v = _perp(a)
    out = []
    for i in range(int(n_az)):
        phi = 2.0 * math.pi * i / int(n_az)
        k = math.cos(phi) * u + math.sin(phi) * v
        out.append(_rot(k, math.radians(tilt_deg)) @ a)
    return np.asarray(out)


class _Geo:
    """The step's models and cutter for the checks of a tilted ball (from statue_ops._LAST_STEP, as the posted
    chord check and the lead-outs read them): the planning model (the generator's body and flute checks), the
    reference model (the chord check), the cutter."""

    def __init__(self):
        from . import statue_ops as SO
        c, g = SO._LAST_STEP.get("chord"), SO._LAST_STEP.get("guard")
        self.chord = c or None
        self.ok = bool(c) and bool(g)
        self.cutter = self.plan = self.ref = None
        if g:
            self.cutter = SO._cutter_back(g["cutter"])
        if self.ok:
            self.ref = SO._guard_model(c)
            try:
                self.plan = SO._resolve_model(c)
            except RuntimeError:              # the part is not known in this process: no tilt (never an unchecked one)
                self.ok = False
        self.ball = self.ok and self.cutter is not None and self.cutter.kind in ("ball", "taper") and \
            self.cutter.centre_offset() > 0

    def tilt_ok(self, tips, axes, centre, margin: float, tilt_max_deg: float) -> np.ndarray:
        """Per tilted pose (tips, axes (n, 3), one ball centre): the generator's rules hold."""
        cut, off = self.cutter, self.cutter.centre_offset()
        tol = float(self.chord["tol"])
        ok = axes[:, 2] >= math.cos(math.radians(tilt_max_deg)) - 1e-9
        d, Q, _, _ = self.ref.query.closest(np.asarray(centre, float)[None, :], cut.r + 2.0)
        if np.isfinite(d[0]) and d[0] > 1e-6:
            n = (np.asarray(centre, float) - Q[0]) / d[0]
            ok &= axes @ n >= math.cos(math.radians(MAX_NORMAL_DEG)) - 1e-9
        else:
            return np.zeros(len(tips), bool)             # the surface under the ball is not known: no tilt
        if ok.any():
            sel = np.nonzero(ok)[0]
            t_from = off + max(cut.r, 1.5 * self.plan.field.cell)
            good = S.body_clear(self.plan.field, tips[sel], axes[sel], cut, t_from, margin)
            ok[sel] = good
            sel = sel[good]
            if len(sel):
                ok[sel] = ~(S.flute_pen(self.plan, cut, tips[sel], axes[sel]) > tol)
        return ok

    def chord_ok(self, ma, sa, mb, sb) -> bool:
        """The posted straight move from the cut ma (spin sa) to mb (spin sb) keeps the chord tolerance."""
        if not self.chord:
            return True
        from . import program
        P = np.array([np.asarray(ma[1], float), np.asarray(mb[1], float)])
        A = np.array([np.asarray(ma[2], float), np.asarray(mb[2], float)])
        R = program.tool_poses(np.eye(4), P, A, np.array([float(sa), float(sb)]))[:, :3, :3]
        c = self.chord
        pen, _ = S.posted_chords(self.ref.query, P, R, c["off"], c["r"], np.array([0]), tol=float(c["tol"]))
        return bool(pen[0] <= float(c["tol"]) + 1e-6)


def repair_cuts(robot, backend, work, F, yaw0, moves, qs, oks, chosen, e_deg, lim, cfg, spins=(), cut=None,
                only=None) -> dict:
    """The ladder on the cut samples the arm does not reach (oks False), in place: moves, qs, oks, chosen and e_deg
    (deg) are changed where a candidate passes. Forward along each pass from the last sample that is reached, then
    backward from the next one. `only`: indices to work on (a search script), None = all.

    A repair is an offset from the generated pose: a rotation of the tool axis about the ball centre, a change of
    the table angle, a change of the spin. No repair is posted as an isolated jump inside a cut (a value per sample
    from a discrete set makes a staircase, and its steps are joint acceleration spikes on the robot):
      - a sample next to a repaired one first tries its neighbour's offset, and any other offset only within the
        step's rates from it (axis_rate and e1_rate, degrees per mm of travel; spin_rate_deg_mm for the spin);
      - where a run of repaired samples meets reached cut samples, its offset is blended into them: a linear ramp
        over the travel the rates ask for, every ramp sample solved from its neighbour in the same arm
        configuration and passed through the checks of a repaired sample; the joint velocities of the span at the
        step's feed must stay under the robot's limits (lithocam.ratecheck) when both are known;
      - a blend that cannot pass un-repairs the sample at that end of the run, and the next one is tried.
    Returns the report ("repair_cut_*", "repair_cases": per case the blend lengths and the peak joint rate)."""
    from . import statue_ops as SO
    from .planner import pruned_wraps, collides
    cut = SO.CUT_KINDS if cut is None else cut
    n = len(moves)
    rep = {"repair_cut_cases": 0, "repair_cut_fixed": 0, "repair_cut_by_rung": {}, "repair_cut_before": {},
           "repair_cut_candidates": 0, "repair_cut_unblended": 0, "repair_cut_blended_samples": 0, "repair_cases": []}
    if not cfg or not cfg.get("cuts", True) or backend is None:
        return rep
    limits = np.c_[robot.lower, robot.upper]
    Fr, wk = SO._frames(work, F, yaw0)
    step = cfg.get("_step") or {}
    margin, tilt_max = float(step.get("margin", 1.0)), float(step.get("tilt_max_deg", 110.0))
    r_axis = max(float(step.get("axis_rate", 2.0) or 2.0), 1e-6)              # deg per mm, the generator's limit
    r_table = max(float(step.get("e1_rate", 1.0) or 1.0), 1e-6)               # deg per mm, the table's limit
    r_spin = max(float(cfg.get("spin_rate_deg_mm", DEFAULTS["spin_rate_deg_mm"])), 1e-6)
    feed = float(step.get("feed", 0.0) or 0.0) / 60.0                         # mm/s
    vmax = step.get("vmax")
    vmax = None if vmax is None else np.asarray(vmax, float)
    geo = _Geo()
    rungs = [str(r) for r in cfg.get("rungs", DEFAULTS["rungs"])]
    budget = int(cfg.get("max_candidates", 1500))
    iscut = [m[0] in cut for m in moves]
    inv_tcp = np.linalg.inv(robot.tcp_offset)
    todo = [k for k in range(n) if iscut[k] and not oks[k] and (only is None or k in only)]
    rep["repair_cut_cases"] = len(todo)
    if not todo:
        return rep
    used = [0]
    nom_m, nom_e = list(moves), np.array(e_deg, float)
    was_ok = list(oks)
    spin0 = {}                    # the spin a sample's offset is counted from
    off = {}                      # k -> {"rung", "value", "w" (3,), "de", "ds", "before", "from"}
    Z3 = np.zeros(3)
    tipd = [np.asarray(m[1], float) for m in moves]

    def dist(i, j):
        return float(np.linalg.norm(tipd[i] - tipd[j]))

    def apply(k, w, de, ds, sp0):
        """The move, table angle and spin of sample k with the offset (w, de, ds)."""
        m, e = nom_m[k], float(nom_e[k]) + float(de)
        if float(np.linalg.norm(w)) > 0 and len(m) > 2:
            tip, ax = np.asarray(m[1], float), np.asarray(m[2], float)
            o = geo.cutter.centre_offset()
            ang = float(np.linalg.norm(w))
            a2 = _rot(np.asarray(w, float) / ang, ang) @ ax
            m = (m[0], tip + o * ax - o * a2, a2) + tuple(m[3:])
        if de and len(m) > 3 and isinstance(m[3], dict):
            m = (m[0], m[1], m[2], dict(m[3], e1=e)) + tuple(m[4:])
        return m, e, float(sp0) + math.radians(float(ds))

    def check(m, e, spin, q_ref, e_ref, near=True):
        """(q, '') when the move m at table angle e (deg) and spin is reached from q_ref and passes, else
        (None, why)."""
        used[0] += 1
        T = SO._pose_of(m, e, yaw0, Fr, wk, spin)
        qq, ok = robot.solve_pose(T, q_ref)
        if not ok:
            return None, "ik"
        qq = pruned_wraps(qq, limits, q_ref)[0]
        if np.any(qq < limits[:, 0] - 1e-9) or np.any(qq > limits[:, 1] + 1e-9):
            return None, "limit"
        if near:
            stepmax = float(np.max(np.abs(qq - q_ref)))
            if stepmax >= lim:
                return None, "jump"
            if stepmax > math.radians(2.0):
                p0 = robot.tcp(q_ref)[:3, 3]
                dev = float(np.linalg.norm(robot.tcp(0.5 * (q_ref + qq))[:3, 3] - 0.5 * (p0 + T[:3, 3])))
                if dev >= 0.003 + 0.02 * float(np.linalg.norm(T[:3, 3] - p0)):
                    return None, "linear"
        if collides(backend, qq, math.radians(float(e))):
            return None, "cell"
        if near and collides(backend, 0.5 * (q_ref + qq), math.radians(0.5 * (float(e) + float(e_ref)))):
            return None, "cell_between"
        return np.asarray(qq, float), ""

    def tilt_fine(k, m, w):
        """A tilted sample keeps the generator's rules."""
        if float(np.linalg.norm(w)) == 0:
            return True
        if not geo.ball:
            return False
        nm = nom_m[k]
        C = np.asarray(nm[1], float) + geo.cutter.centre_offset() * np.asarray(nm[2], float)
        return bool(geo.tilt_ok(np.asarray(m[1], float)[None, :], np.asarray(m[2], float)[None, :], C, margin,
                                tilt_max)[0])

    def chord_pair(ia, ma, sa, ib, mb, sb):
        if not geo.chord or not (iscut[ia] and iscut[ib] and mb[0] == "feed"):
            return True
        return geo.chord_ok(ma, sa, mb, sb)

    def chords_ok(k, m, spin, j):
        """The posted moves that meet at k (from its neighbour j, and to the reached cut on its other side)."""
        if not geo.chord:
            return True
        if j < k and not chord_pair(j, moves[j], chosen[j], k, m, spin):
            return False
        if j > k and not chord_pair(k, m, spin, j, moves[j], chosen[j]):
            return False
        o = k + (k - j)                                 # the sample on the other side
        if 0 <= o < n and iscut[o] and oks[o]:
            if o > k and not chord_pair(k, m, spin, o, moves[o], chosen[o]):
                return False
            if o < k and not chord_pair(o, moves[o], chosen[o], k, m, spin):
                return False
        return True

    def within_rates(c, ref, d):
        """The offset c may follow the neighbour's offset ref over d mm of travel."""
        return (math.degrees(float(np.linalg.norm(c[0] - ref["w"]))) <= r_axis * d + 1e-9 and
                abs(c[1] - ref["de"]) <= r_table * d + 1e-9 and abs(c[2] - ref["ds"]) <= r_spin * d + 1e-9)

    def levels(k, j):
        """(rung, value, [(w, de, ds)], near) by size; next to a repaired sample its offset comes first."""
        ref = off.get(j)
        if ref is not None and ref["rung"] != "config":
            yield ref["rung"], ref["value"], [(ref["w"], ref["de"], ref["ds"])], True
        yield "follow", 0.0, [(Z3, 0.0, 0.0)], True
        d = dist(k, j)
        for r in rungs:
            if r == "spin":
                for v in cfg.get("spin_deg", ()):
                    v = float(v)
                    c = [(Z3, 0.0, s_ * v) for s_ in ((1.0, -1.0) if v < 180.0 else (1.0,))]
                    yield "spin", v, [x for x in c if ref is None or within_rates(x, ref, d)], True
            elif r == "tilt" and geo.ball:
                ax = np.asarray(nom_m[k][2], float)
                u, v2 = _perp(ax / max(float(np.linalg.norm(ax)), 1e-12))
                na = int(cfg.get("tilt_azimuths", 16))
                for v in cfg.get("tilt_deg", ()):
                    c = [((math.cos(2 * math.pi * i / na) * u + math.sin(2 * math.pi * i / na) * v2) *
                          math.radians(float(v)), 0.0, 0.0) for i in range(na)]
                    yield "tilt", float(v), [x for x in c if ref is None or within_rates(x, ref, d)], True
            elif r == "table":
                for v in cfg.get("table_deg", ()):
                    c = [(Z3, s_ * float(v), 0.0) for s_ in (1.0, -1.0)]
                    yield "table", float(v), [x for x in c if ref is None or within_rates(x, ref, d)], True
            elif r == "config" and cfg.get("config", True):
                yield "config", 0.0, [], False

    def config_candidates(k, m, e, q_ref):
        """Other arm configurations of the cut k: every IK branch at the step's spins, the cell clear at the cut
        and at its entry 2 mm above (as split_unfollowed re-enters), and how many of the next unreached cuts
        follow from it."""
        fn = getattr(backend, "ik_layer_fn", None)
        out = []
        if fn is None or not len(spins):
            return out
        poses = [SO._pose_of(m, e, yaw0, Fr, wk, float(s_)) @ inv_tcp for s_ in spins]
        if cfg.get("config_same_posture"):
            # the step keeps one arm posture (studio.posture): another wrist branch only, never the other side of
            # joint 1 or the other elbow
            from . import posture
            if cfg.get("config_same_wrist"):         # the wrist branch is kept too: the same branch code only
                c = int(posture.classify_code(robot, np.asarray(q_ref, float)[None])[0])
                if c < 0:
                    return out
                layer = fn([poses], branches=[c])
            else:
                p = int(posture.classify(robot, np.asarray(q_ref, float)[None])[0])
                if p < 0:
                    return out
                layer = fn([poses], branches=posture.branches_of(p))
        else:
            layer = fn([poses])
        if layer is None:
            return out
        Q, I = layer(0, q_ref)
        for qq, ci in zip(np.asarray(Q, float).reshape(-1, robot.dof), np.asarray(I).reshape(-1)):
            used[0] += 1
            if float(np.max(np.abs(qq - q_ref))) < lim:
                continue                                  # the same configuration: the rungs before tried it
            if collides(backend, qq, math.radians(e)):
                continue
            sp = float(spins[int(ci)])
            ent = ("rapid", np.asarray(m[1], float) + S._away(m[2]) * 2.0, np.asarray(m[2], float)) + tuple(m[3:])
            qe, why = check(ent, e, sp, qq, e)
            if qe is None:
                continue
            run, qc = 1, qq
            for kk in range(k + 1, min(k + 40, n)):
                if not iscut[kk] or oks[kk]:
                    break
                qn, why = check(nom_m[kk], float(nom_e[kk]), sp, qc, float(nom_e[kk - 1]))
                if qn is None:
                    break
                run, qc = run + 1, qn
            out.append((qq, m, e, sp, run))
        return out

    def work_on(k, j):
        """Sample k from its reached neighbour j. True when repaired."""
        q_ref, e_ref = np.asarray(qs[j], float), float(e_deg[j])
        sp0 = spin0.get(j, float(chosen[j]))
        before, start = None, used[0]
        for rung, value, cands, near in levels(k, j):
            if used[0] - start > budget:
                break
            if rung == "config":
                if j > k:
                    continue                              # a new configuration is entered forward only
                cc = [c for c in config_candidates(k, nom_m[k], float(nom_e[k]), q_ref)
                      if c[4] >= int(cfg.get("config_min_run", 3))]
                if not cc:
                    continue
                best = max(c[4] for c in cc)
                q, m, e, sp, run = pick(robot, [c for c in cc if c[4] == best], q_ref)
                moves[k], qs[k], oks[k], chosen[k], e_deg[k] = m, q, True, sp, e
                spin0[k] = sp
                off[k] = {"rung": "config", "value": float(run), "w": Z3, "de": 0.0, "ds": 0.0, "before": before or "",
                          "from": j}
                return True
            passing = []
            for w, de, ds in cands:
                m, e, sp = apply(k, w, de, ds, sp0)
                if not tilt_fine(k, m, w):
                    continue
                q, why = check(m, e, sp, q_ref, e_ref, near)
                if before is None:
                    before = why or "follows from the repaired neighbour"
                if q is None:
                    continue
                if (float(np.linalg.norm(w)) > 0 or de or ds) and not chords_ok(k, m, sp, j):
                    continue
                passing.append((q, m, e, sp, w, de, ds))
            if passing:
                q, m, e, sp, w, de, ds = pick(robot, passing, q_ref)
                moves[k], qs[k], oks[k], chosen[k], e_deg[k] = m, q, True, sp, e
                spin0[k] = sp0
                off[k] = {"rung": rung, "value": float(value), "w": np.asarray(w, float), "de": float(de),
                          "ds": float(ds), "before": before or "", "from": j}
                return True
        rep["repair_cut_before"][before or "none"] = rep["repair_cut_before"].get(before or "none", 0) + 1
        return False

    for k in todo:                                       # forward
        if k > 0 and oks[k - 1]:
            work_on(k, k - 1)
    for k in reversed(todo):                             # backward, from the next cut that is reached
        if not oks[k] and k + 1 < n and oks[k + 1] and iscut[k + 1]:
            work_on(k, k + 1)

    # ---- no isolated jump: the offset of a run of repaired samples is blended into the reached cuts beside it
    def changed(k):
        o = off.get(k)
        return o is not None and o["rung"] != "config" and (float(np.linalg.norm(o["w"])) > 0 or o["de"] or o["ds"])

    def need_mm(o):
        return max(math.degrees(float(np.linalg.norm(o["w"]))) / r_axis, abs(o["de"]) / r_table, abs(o["ds"]) / r_spin)

    def unrepair(k):
        moves[k], oks[k], e_deg[k] = nom_m[k], False, nom_e[k]
        off.pop(k, None)
        rep["repair_cut_unblended"] += 1

    def ramp(a, side):
        """Reached, unrepaired cut samples beside the run end a (side -1: before, +1: after) with their share of
        its offset, nearest first; None when the cut is too short for the ramp."""
        o = off[a]
        L = need_mm(o)
        out, d, i = [], 0.0, a + side
        while 0 <= i < n and iscut[i] and was_ok[i] and oks[i] and not changed(i):
            d += dist(i, i - side)
            if d >= L - 1e-9:
                return out, L
            out.append((i, 1.0 - d / L))
            i += side
        if not out and not (0 <= i < n and iscut[i] and was_ok[i]):
            return out, 0.0                      # the run ends where the pass ends or is split: nothing to blend
        return None, L

    def blend_run(a, b):
        """Blend both ends of the run a..b; returns (ok, which end failed, staged changes, blend mm, peak rate)."""
        pre, Lf = ramp(a, -1)
        if pre is None:
            return False, "front", None, 0.0, 0.0
        post, Lb = ramp(b, +1)
        if post is None:
            return False, "back", None, 0.0, 0.0
        if not pre and not post:
            return True, "", {}, 0.0, 0.0
        first = (pre[-1][0] if pre else a)
        chain = [(i, t, off[a]) for i, t in reversed(pre)] + [(k, 1.0, off[k]) for k in range(a, b + 1)] + \
                [(i, t, off[b]) for i, t in post]
        stage = {}
        jp = first - 1
        if not (jp >= 0 and oks[jp]):
            return False, "front", None, 0.0, 0.0
        qp, ep, mp, sp_p = np.asarray(qs[jp], float), float(e_deg[jp]), moves[jp], float(chosen[jp])
        for i, t, o in chain:
            sp0 = spin0.get(i, float(chosen[i]) if was_ok[i] else float(chosen[i]) - math.radians(o["ds"]))
            w = o["w"] * t
            m, e, sp = apply(i, w, o["de"] * t, o["ds"] * t, sp0)
            end = "front" if i < a or (a <= i <= b and not post) or i <= (a + b) // 2 else "back"
            if not tilt_fine(i, m, w):
                return False, end, None, 0.0, 0.0
            q, why = check(m, e, sp, qp, ep, True)
            if q is None or not chord_pair(i - 1, mp, sp_p, i, m, sp):
                return False, end, None, 0.0, 0.0
            stage[i] = (m, q, sp, e)
            qp, ep, mp, sp_p = q, e, m, sp
        last = chain[-1][0]
        nx = last + 1
        if nx < n and iscut[nx] and oks[nx]:
            if float(np.max(np.abs(np.asarray(qs[nx], float) - qp))) >= lim or \
                    not chord_pair(last, mp, sp_p, nx, moves[nx], chosen[nx]):
                return False, "back", None, 0.0, 0.0
        peak = 0.0
        if feed > 0:
            idx = [jp] + [c[0] for c in chain]
            for i0, i1 in zip(idx[:-1], idx[1:]):
                d = max(dist(i0, i1), 1e-6)
                q0 = np.asarray(qs[i0], float) if i0 not in stage else stage[i0][1]
                v = np.abs(stage[i1][1] - q0) / (d / feed)
                peak = max(peak, float(v.max()))
                if vmax is not None and len(vmax) == len(v) and np.any(v > vmax + 1e-9):
                    return False, ("front" if i1 <= (a + b) // 2 else "back"), None, 0.0, 0.0
        return True, "", stage, max(Lf, Lb), peak

    blend_of = {}
    k = 0
    while k < n:
        if not changed(k):
            k += 1
            continue
        a = b = k
        while b + 1 < n and changed(b + 1):
            b += 1
        nxt = b + 1
        while a <= b:
            ok, end, stage, L, peak = blend_run(a, b)
            if ok:
                for i, (m, q, sp, e) in stage.items():
                    if not changed(i):
                        rep["repair_cut_blended_samples"] += 1
                    moves[i], qs[i], chosen[i], e_deg[i] = m, q, sp, e
                for i in range(a, b + 1):
                    blend_of[i] = (L, peak)
                break
            if end == "back":
                unrepair(b)
                b -= 1
            else:
                unrepair(a)
                a += 1
        k = nxt
    # samples that followed from a repaired neighbour which was then un-repaired are checked again by
    # split_unfollowed (the joint step from the cut before them), as every sample is
    for k in sorted(off):
        if not oks[k]:
            continue
        o = off[k]
        rep["repair_cut_fixed"] += 1
        rep["repair_cut_by_rung"][o["rung"]] = rep["repair_cut_by_rung"].get(o["rung"], 0) + 1
        if len(rep["repair_cases"]) < CASES_KEPT:
            q = np.asarray(qs[k], float)
            lm, w_ = margins(robot, q)
            L, peak = blend_of.get(k, (0.0, 0.0))
            j = o["from"]
            rep["repair_cases"].append({
                "kind": "cut", "index": int(k), "from": int(j), "rung": o["rung"], "value": float(o["value"]),
                "before": o["before"], "tip": [round(float(v), 2) for v in np.asarray(nom_m[k][1], float)],
                "axis_before": [round(float(v), 4) for v in np.asarray(nom_m[k][2], float)],
                "joint_limit_margin": round(lm, 4), "wrist_sin_q5": round(w_, 4),
                "joint_step_deg": round(math.degrees(float(np.max(np.abs(q - np.asarray(qs[j], float))))), 2),
                "blend_mm": round(float(L), 2), "peak_joint_rate_deg_s": round(math.degrees(peak), 2)})
    rep["repair_cut_candidates"] = used[0]
    return rep


def end_levels(T, off_m: float, cfg, ball: bool):
    """The ladder of a link end whose pose T (4x4, robot base frame, metres; z from the flange to the tip) failed:
    (rung, value, [(T', table change deg)]) per size. spin: about the tool axis; tilt (ball tools): about the ball
    centre, off_m behind the tip; table: the same part-frame pose at another table angle (the caller turns it)."""
    T = np.asarray(T, float)
    z = T[:3, 2]
    for r in cfg.get("rungs", DEFAULTS["rungs"]):
        if r == "spin":
            for d in cfg.get("spin_deg", ()):
                out = []
                for s in ((1.0, -1.0) if float(d) < 180.0 else (1.0,)):
                    X = T.copy()
                    X[:3, :3] = T[:3, :3] @ _rot(np.array([0.0, 0.0, 1.0]), math.radians(s * float(d)))
                    out.append((X, 0.0))
                yield "spin", float(d), out
        elif r == "tilt" and ball and off_m > 0:
            c = T[:3, 3] - z * off_m
            u, v = _perp(z)
            for d in cfg.get("tilt_deg", ()):
                out = []
                na = int(cfg.get("tilt_azimuths", 8))
                for i in range(na):
                    phi = 2.0 * math.pi * i / na
                    Rw = _rot(math.cos(phi) * u + math.sin(phi) * v, math.radians(float(d)))
                    X = T.copy()
                    X[:3, :3] = Rw @ T[:3, :3]
                    X[:3, 3] = c + Rw @ (T[:3, 3] - c)
                    out.append((X, 0.0))
                yield "tilt", float(d), out
        elif r == "table":
            for d in cfg.get("table_deg", ()):
                yield "table", float(d), [(T, float(d)), (T, -float(d))]
