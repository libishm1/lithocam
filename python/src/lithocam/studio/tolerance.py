"""Tolerance profile: the compute tolerances of a program derived from one stated machining tolerance per stage.

Opt-in. Nothing in lithocam reads a profile unless a caller applies one (apply_to_station); a station without one
plans exactly as before, and ToleranceProfile.current() is the identity (today's values, unchanged).

The rule (docs/TOLERANCE.md, outputs/2026-11-17/tolerance/TOLERANCE_BUDGET.md):
  T      the dimensional accuracy the cell achieves at a stage (mm), stated by the user or a suggested value;
  delta  the share by which compute may grow the result's error (0.10: the error grows by at most 10 %);
  k      the number of independent compute contributions to the cut surface's position (2: the part mesh and the
         posted path), combined by root-sum-square with T:
             sqrt(T^2 + k e^2) <= (1 + delta) T   =>   e = T sqrt(((1 + delta)^2 - 1) / k)
  e is the budget of each contribution: the chord tolerance of the posted path (refined to e/2, simplified within
  e/2: statue.refine_chords and studio.program, as today) and the part mesh deviation.

Quality tolerances (chord, simplification, part mesh) are derived from e. Floors (scallop, leftover limit, coverage
threshold) must not be finer than T: a cusp target below what the cell holds is not achievable. Safety tolerances
(the link guard, collision geometry, link sampling) are never derived coarser: a profile keeps them, and a coarser
check resolution must come with a tighter threshold (check_resolution). Integrity tolerances (the Cartesian
read-back of the posted program) check arithmetic and frames, not machining, and are fixed.

A stage with no stated or suggested T leaves its derived values unset (None); the steps keep their own values and
report() says the check is unset."""
from __future__ import annotations

import copy
import json
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

STAGES = ("rough", "semi", "finish", "detail")

# Suggested machining tolerance per stage (mm), with sources. SUGGESTED, not measured on a lithocam cell; the owner
# states the cell's own values. Locators: outputs/2026-11-17/tolerance/TOLERANCE_BUDGET.md section 2.
SUGGESTED: Dict[str, Dict[str, Any]] = {
    "rough": {"T_mm": 2.0, "source": "robot-milled sandstone to within 2 mm of the final surface, left for the "
                                     "carver (Hayes 2015, 10.5194/isprsannals-ii-5-w3-97-2015); robot wire-sawn "
                                     "marble within +/-2 mm of the model (Zhang 2024, 10.1093/jcde/qwae094)"},
    "semi": {"T_mm": 1.0, "source": "robot finishing of limestone within the +/-1 mm band accepted before manual "
                                    "refinement (Cong 2025, 10.3390/machines13121097)"},
    "finish": {"T_mm": 0.3, "source": "lower end of measured robot-milled stone deviation: RMSE 0.29 mm mean on "
                                      "low-complexity limestone regions (Cong 2025), RMS 0.68 mm on a limestone "
                                      "insert (Niquet-Herrero 2026, 10.1186/s43238-026-00323-2)"},
    "detail": {"T_mm": 0.15, "source": "heavy robot after calibration and compensation, non-stone: about 0.14 mm "
                                       "absolute accuracy, ABB IRB 6600 (Nan 2025, Chin. J. Aeronaut. 39(9) 103827); "
                                       "floor: path repeatability RT 0.10 mm of the IRB 6700-200/2.60 (ABB "
                                       "ROB0252EN Rev.J 2019)"},
}

# Stage of a step kind when the step does not state one (step parameter "stage").
KIND_STAGE = {"statue_rough": "rough", "statue_finish5": "finish", "statue_rest": "detail", "statue_trace": "detail"}

# Today's values (reproduced by ToleranceProfile.current(); listed for report()).
CURRENT = {
    "chord_tol_mm": 0.05,              # statue.CHORD_TOL, catalogue default of statue_finish5 and statue_rest
    "guard_tol_mm": 0.3,               # statue_ops.CutterGuard ball_tol: cutting part in the part on link samples
    "guard_sphere_step_mm": 2.0,       # statue_ops.CutterGuard.CUTTING_STEP_MM
    "link_sample_mm": 5.0,             # studio.program link samples (statue moves)
    "collision_piece_mm": 25.0,        # planner.MESH_PIECE_MM (convex pieces contain the part: conservative)
    "field_cell_mm": 4.0,              # catalogue default of the statue steps' clearance voxel
    "readback_text_mm": 0.002,         # program.READBACK_TEXT_MM
    "readback_fk_mm": 0.01,            # program.READBACK_FK_MM
}

# Every quantity the budget covers: its kind and how the profile treats it.
QUANTITIES: Dict[str, Dict[str, str]] = {
    "chord_tol_mm": {"kind": "quality (limit)", "rule": "e (the path share); refined to e/2, simplified within e/2; "
                                                        "the posted-chord gate checks it exactly (CHORD_GOUGE)"},
    "simplify_tol_mm": {"kind": "quality", "rule": "e/2 (step parameter tolerance)"},
    "part_mesh_mm": {"kind": "quality", "rule": "<= e (the mesh share); reported against the decimation tolerance"},
    "scallop_mm": {"kind": "quality (floor)", "rule": ">= T: a cusp target below T is not achievable"},
    "leftover_tol_mm": {"kind": "quality (floor)", "rule": ">= T (rest-ladder region and coverage threshold)"},
    "stock_cell_mm": {"kind": "measurement", "rule": "a voxel or Z-map stock supports claims of at least one cell; "
                                                     "claims finer than the cell come from exact distances"},
    "point_spacing_mm": {"kind": "quality (seed)", "rule": "not derived: the chord refinement bounds the deviation "
                                                           "whatever the seed spacing"},
    "guard_tol_mm": {"kind": "safety", "rule": "never coarser than today; a coarser sphere step h tightens it by "
                                               "h^2 / (8 r)"},
    "collision_piece_mm": {"kind": "safety", "rule": "conservative at any cell (each convex piece contains its part "
                                                     "of the solid); a coarser cell only refuses more"},
    "link_sample_mm": {"kind": "safety", "rule": "not derived; swept checks cover between samples"},
    "field_cell_mm": {"kind": "safety (prefilter)", "rule": "not derived; a coarser cell needs its margin grown by "
                                                            "the cell growth / 3"},
    "readback_mm": {"kind": "integrity", "rule": "fixed: checks post arithmetic and frames, not machining"},
}


def budget_share(T: float, delta: float = 0.10, k: int = 2) -> float:
    """The largest error e of each of k independent compute contributions such that sqrt(T^2 + k e^2) stays within
    (1 + delta) T."""
    if T is None or T <= 0 or delta <= 0 or k < 1:
        raise ValueError("budget_share needs T > 0, delta > 0, k >= 1")
    return float(T) * math.sqrt(((1.0 + delta) ** 2 - 1.0) / k)


def floor_to(x: float, q: float = 0.001) -> float:
    """x rounded down to q (a derived tolerance is never rounded up)."""
    return math.floor(x / q + 1e-9) * q


def sphere_underread(h: float, r: float) -> float:
    """The small-penetration estimate of how far a chain of spheres of radius r every h along an axis under-reads
    the cylinder they stand for: h^2 / (8 r) (the bound quoted in CutterGuard and statue.split_flute_contacts). It
    holds at the surface only; check_resolution gives the exact threshold at a penetration tol."""
    return float(h) ** 2 / (8.0 * float(r))


def check_resolution(tol: float, h: float, r: float) -> float:
    """The threshold a sphere-chain check (spheres of radius r, centres at most h apart, both ends included) must
    use so that it never passes a pose the exact cylinder check refuses (penetration > tol): an obstacle point at
    distance D = r - p from the axis is at most sqrt(D^2 + h^2 / 4) from the nearest centre, so the chain reads at
    least r - sqrt((r - p)^2 + h^2 / 4), increasing in p. Returns that reading at p = tol (negative: the chain cannot
    see a penetration of tol midway between two spheres; refuse any contact or shorten h)."""
    r, tol, h = float(r), float(tol), float(h)
    return r - math.sqrt(max(r - tol, 0.0) ** 2 + h * h / 4.0)


@dataclass
class ToleranceProfile:
    """One stated machining tolerance per stage and the rule's settings; `overrides` sets a quantity directly
    (per stage: {"finish": {"chord_tol_mm": 0.08}}, or for every stage: {"chord_tol_mm": 0.08})."""
    name: str = "custom"
    machining_mm: Dict[str, Optional[float]] = field(default_factory=dict)
    delta: float = 0.10
    k: int = 2
    overrides: Dict[str, Any] = field(default_factory=dict)
    identity: bool = False             # current(): change nothing

    @classmethod
    def current(cls) -> "ToleranceProfile":
        """Today's behaviour exactly: apply_to_station returns the station unchanged."""
        return cls(name="current", identity=True)

    @classmethod
    def suggested(cls, delta: float = 0.10) -> "ToleranceProfile":
        """The suggested machining tolerances of SUGGESTED (sourced; not the default of any program)."""
        return cls(name="suggested", machining_mm={s: SUGGESTED[s]["T_mm"] for s in STAGES}, delta=delta)

    @classmethod
    def uniform(cls, T: float, name: str = "", delta: float = 0.10) -> "ToleranceProfile":
        return cls(name=name or "uniform {:g} mm".format(T), machining_mm={s: float(T) for s in STAGES}, delta=delta)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ToleranceProfile":
        if d.get("identity") or d.get("name") == "current" and not d.get("machining_mm"):
            return cls.current()
        return cls(name=str(d.get("name", "custom")), machining_mm=dict(d.get("machining_mm", {})),
                   delta=float(d.get("delta", 0.10)), k=int(d.get("k", 2)), overrides=dict(d.get("overrides", {})),
                   identity=bool(d.get("identity", False)))

    def to_dict(self) -> Dict[str, Any]:
        return {"name": self.name, "machining_mm": dict(self.machining_mm), "delta": self.delta, "k": self.k,
                "overrides": copy.deepcopy(self.overrides), "identity": self.identity}

    def _override(self, stage: str, q: str):
        per = self.overrides.get(stage)
        if isinstance(per, dict) and q in per:
            return per[q]
        return self.overrides.get(q)

    def derive(self, stage: str) -> Dict[str, Optional[float]]:
        """The derived compute tolerances of a stage (mm). None where the stage has no T and no override."""
        if stage not in STAGES:
            raise ValueError("unknown stage {!r} (one of {})".format(stage, ", ".join(STAGES)))
        T = None if self.identity else self.machining_mm.get(stage)
        out: Dict[str, Optional[float]] = {"T_mm": T, "share_mm": None, "chord_tol_mm": None,
                                           "simplify_tol_mm": None, "part_mesh_mm": None,
                                           "scallop_min_mm": None, "leftover_min_mm": None}
        if T is not None and T > 0:
            e = budget_share(T, self.delta, self.k)
            out.update(share_mm=e, chord_tol_mm=floor_to(e), simplify_tol_mm=floor_to(e / 2.0),
                       part_mesh_mm=floor_to(e), scallop_min_mm=float(T), leftover_min_mm=float(T))
        for q in list(out):
            v = None if self.identity else self._override(stage, q)
            if v is not None:
                out[q] = float(v)
        if self._override(stage, "chord_tol_mm") is not None and self._override(stage, "simplify_tol_mm") is None:
            out["simplify_tol_mm"] = floor_to(out["chord_tol_mm"] / 2.0)
        return out


def stage_of(step: Dict[str, Any]) -> Optional[str]:
    """The stage of a station step: its parameter "stage", else KIND_STAGE by kind, else None (not touched)."""
    st = str((step.get("params") or {}).get("stage", "") or "").strip()
    return st if st in STAGES else KIND_STAGE.get(step.get("kind", ""))


def _chain_update(prev, wanted) -> Tuple[Any, bool]:
    """A `previous` chain (JSON text) with every entry's quality values set as `wanted` gives them, at every depth
    (an entry's own `previous` too), in the order apply_to_station sets them on the steps themselves, so an entry
    equals the step it was copied from. Returns (text, changed); text that is not a JSON list is returned as is."""
    if not (isinstance(prev, str) and prev.strip().startswith("[")):
        return prev, False
    try:
        chain = json.loads(prev)
    except ValueError:
        return prev, False
    if not isinstance(chain, list):
        return prev, False
    moved = False
    for e in chain:
        if not isinstance(e, dict):
            continue
        ep = e.setdefault("params", {})
        _, w = wanted({"kind": e.get("kind"), "params": ep})
        for key, v in w.items():
            if ep.get(key) is None or abs(float(ep[key]) - v) > 1e-12:
                ep[key] = v
                moved = True
        sub, m = _chain_update(ep.get("previous"), wanted)
        if m:
            ep["previous"] = sub
            moved = True
    return (json.dumps(chain) if moved else prev), moved


def apply_to_station(station: Dict[str, Any], profile: ToleranceProfile) -> Tuple[Dict[str, Any], List[Dict]]:
    """A copy of a station (its JSON dict) with the profile's quality tolerances written into the steps it knows
    (KIND_STAGE or a "stage" parameter): chord_tol on the statue ball steps (statue_finish5, statue_rest), the
    simplification tolerance on every statue step. Safety and integrity tolerances are not touched. A value the
    profile leaves unset (None) keeps the step's own. Returns (station, changes); the identity profile returns an
    equal copy and no changes. The station records the profile under "tolerance_profile" (not read by planning)."""
    st = copy.deepcopy(station)
    if profile.identity:
        return st, []
    changes: List[Dict] = []

    def wanted(s):
        stage = stage_of(s)
        if stage is None:
            return stage, {}
        d = profile.derive(stage)
        want = {}
        if s.get("kind") in ("statue_finish5", "statue_rest") and d["chord_tol_mm"] is not None:
            want["chord_tol"] = d["chord_tol_mm"]
        if d["simplify_tol_mm"] is not None:
            want["tolerance"] = d["simplify_tol_mm"]
        return stage, want

    for prog in st.get("programs", []):
        for i, s in enumerate(prog.get("steps", [])):
            stage, want = wanted(s)
            if stage is None:
                continue
            p = s.setdefault("params", {})
            for key, v in want.items():
                old = p.get(key)
                if old is None or abs(float(old) - v) > 1e-12:
                    changes.append({"program": prog.get("name"), "step": i, "kind": s.get("kind"), "stage": stage,
                                    "param": key, "old": old, "new": v})
                    p[key] = v
            # the earlier steps a rest or trace step regenerates for its leftover region (parameter "previous",
            # JSON [{kind, tool, params}], nested: an earlier rest step carries its own chain) take the same values,
            # so the region comes from the passes that run and the generator's cache keys match the steps' own
            new_prev, moved = _chain_update(p.get("previous"), wanted)
            if moved:
                p["previous"] = new_prev
                changes.append({"program": prog.get("name"), "step": i, "kind": s.get("kind"),
                                "stage": stage, "param": "previous", "old": "(chain)", "new": "(chain)"})
    st["tolerance_profile"] = profile.to_dict()
    return st, changes


def report(station: Dict[str, Any], profile: ToleranceProfile, decimate_mm: Optional[float] = None,
           robot_rt_mm: Optional[float] = None) -> List[Dict[str, Any]]:
    """Per statue step: the stage, its T, each quality value in the station against the derived one, and the floor
    checks (scallop and leftover limit not finer than T; T not finer than the robot's path repeatability). Status
    "unset" where the stage has no T: the check is not made."""
    rows = []
    for prog in station.get("programs", []):
        for i, s in enumerate(prog.get("steps", [])):
            stage = stage_of(s)
            if stage is None:
                continue
            d = profile.derive(stage)
            p = s.get("params") or {}
            T = d["T_mm"]
            row = {"program": prog.get("name"), "step": i, "kind": s.get("kind"), "label": s.get("label", ""),
                   "stage": stage, "T_mm": T, "derived": d, "checks": []}
            if T is None:
                row["checks"].append(("all", "unset: no machining tolerance stated for stage " + stage))
            else:
                ch = p.get("chord_tol", CURRENT["chord_tol_mm"] if s.get("kind") in ("statue_finish5", "statue_rest")
                           else None)
                if ch is not None and d["chord_tol_mm"] is not None:
                    r = float(ch) / d["chord_tol_mm"]
                    row["checks"].append(("chord_tol", "{:g} mm is {:.2f} x the derived {:g} mm ({})".format(
                        float(ch), r, d["chord_tol_mm"], "finer than the cell needs" if r < 0.999 else
                        "coarser than the budget" if r > 1.001 else "equal")))
                for key in ("scallop", "leftover_tol"):
                    v = float(p.get(key, 0.0) or 0.0)
                    if v > 0 and v < T:
                        row["checks"].append((key, "{:g} mm is finer than T = {:g} mm: not achievable".format(v, T)))
                if robot_rt_mm is not None and T < robot_rt_mm:
                    row["checks"].append(("T", "{:g} mm is finer than the robot's path repeatability {:g} mm".format(
                        T, robot_rt_mm)))
                if decimate_mm is not None and d["part_mesh_mm"] is not None and decimate_mm > d["part_mesh_mm"]:
                    row["checks"].append(("part_mesh", "decimation {:g} mm exceeds the mesh share {:g} mm".format(
                        decimate_mm, d["part_mesh_mm"])))
            rows.append(row)
    return rows
