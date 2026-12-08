# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The independent post checker (owner plan 2026-12-05, plans/PLAN_INDEPENDENT_CHECKER_AND_FUZZ_2026-12-05.md part 1).
No Qt.

It runs after the post gate has written a program (studio.program.write_checked) and checks the program again with
its own code: lithocam.verify.readback reads the posted files, lithocam.verify.scene builds its own collision scene,
lithocam.verify.motion proves every posted sample and the motion between samples with the exact-reference distance
(lithocam.verify.exactdist), lithocam.verify.rules re-derives the limits, the cable allowance, the tool-upright rule and
the cones, the zones, the link travel, the twist run rule and the unwind procedure. It shares only the robot's kinematic
model and the geometry and data loaders with the planner, never a collision verdict or the post validator's code.

A post claims that every check passed (the plan's collision verdicts, the gate's rules). Any finding of the checker
therefore disagrees with a planner verdict: the post is refused (PostRefused) and a minimal reproducer is saved under
qms/records/verify_findings/ (LITHOCAM_VERIFY_FINDINGS names another folder). It is a bug by definition.

Not compared: collisions of a plan posted without collision checks (allow_no_collisions: the plan claims none); the
cutting part and the wire against the part; arm link against arm link; the stock extra of the stock guard (a smaller
gap than the planner keeps). A plan posted with allow_unreachable may hold up to its stated number of contacts.

Resolution rule (lithocam.verify.motion): a gap below a pair's required clearance by more than the posted resolution
(program.READBACK_FK_MM) refuses the post; a gap within that resolution of the clearance is a NEAR line, a WARNING in
the report and in the posted header, never a silent pass; a piece proven neither way refuses (fail closed).

Switch (owner decision 2026-12-07 for 0.1.0a3, a simulation and dry-run alpha): EXPERIMENTAL and OFF by default.
LITHOCAM_VERIFY=1 (on, true, yes) runs it on every post (machine and SIMULATION ONLY); unset or anything else: off.
Every post's header states it: "independent checker: not run (experimental, off by default)", or, when it ran, its
result ("independent checker result: PASS ..."; any disagreement refuses the post). Tests that need it set it
themselves. The controller dry run package (production=False) never runs it (it carries no header).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from . import motion as M
from . import readback as RB
from . import rules as RU
from .scene import Scene

ENV = "LITHOCAM_VERIFY"
ENV_FINDINGS = "LITHOCAM_VERIFY_FINDINGS"
JOINT_TOL = 1e-5            # rad: posted joints against the records
E1_TOL = 1e-3               # deg
POSE_MM, POSE_DEG = 0.01, 0.01     # a posted Cartesian target against FK of its posted joints under the TCP in force
HEADER_ON = ("independent checker: ON (experimental, LITHOCAM_VERIFY=1) - the post is refused unless it agrees with "
             "every planner verdict")
HEADER_OFF = "independent checker: not run (experimental, off by default)"


def _repo_root() -> Path:
    import lithocam
    return Path(lithocam.__file__).resolve().parents[3]


def source_checkout() -> bool:
    """True when lithocam runs from a source checkout (not frozen, the repository's .git beside python/)."""
    if getattr(sys, "frozen", False):
        return False
    return (_repo_root() / ".git").exists()


def enabled() -> bool:
    """LITHOCAM_VERIFY=1 (or on, true, yes) runs the checker; unset or anything else: off (the release default,
    owner decision 2026-12-07: experimental)."""
    v = os.environ.get(ENV)
    return v is not None and v.strip().lower() in ("1", "on", "true", "yes")


def header_line() -> str:
    """The header line written before the checker runs: HEADER_ON when it will run, else HEADER_OFF."""
    return HEADER_ON if enabled() else HEADER_OFF


def result_line(rep: "Report") -> str:
    """The header line of a checker that ran and agreed: its result (a disagreement refuses the post instead)."""
    near = sum(1 for x in rep.lines if x.startswith("NEAR:"))
    return "independent checker result: PASS ({} check line(s){})".format(
        len(rep.lines), "; {} NEAR, see the warnings".format(near) if near else "")


def near_header(rep: "Report") -> List[str]:
    """The header warning of the near passes (the resolution rule, lithocam.verify.motion): never a silent pass."""
    return ["WARNING: independent checker: " + x for x in rep.lines if x.startswith("NEAR:")]


class Report:
    def __init__(self):
        self.findings: List[dict] = []
        self.lines: List[str] = []
        self.notes: List[str] = []
        self.cost: Dict[str, float] = {}
        self.reproducer: Optional[str] = None

    @property
    def ok(self) -> bool:
        return not self.findings

    def text(self) -> str:
        f = self.findings[0]
        more = "" if len(self.findings) == 1 else " (and {} more)".format(len(self.findings) - 1)
        return ("not posted: the independent checker (lithocam.verify) disagrees with the planner: record {} ({}), "
                "{}: {}{}. A reproducer is saved in {}".format(f.get("record"), f.get("kind"), f.get("rule"),
                                                                f.get("text"), more, self.reproducer or "(not saved)"))


# ------------------------------------------------------------------------------------------------ read-back
def _pose_err(A, B):
    d = float(np.linalg.norm(A[:3, 3] - B[:3, 3])) * 1000.0
    return d, math.degrees(M._rot_angle(A[:3, :3].T @ B[:3, :3]))


def check_readback(robot, records, text, dialect, base_frame, rep: Report) -> Optional[np.ndarray]:
    """Posted motions against the records; returns the posted joints (rows) when every motion was read."""
    mot = RB.read(text, dialect)
    moves = [(k, r) for k, r in enumerate(records) if r.kind in ("movej", "movel")]
    if mot is None:
        rep.lines.append("read-back: not read ({} has no reader in lithocam.verify); the records' joints are "
                         "checked".format(dialect))
        return None

    def bad(k, kind, text_):
        rep.findings.append(dict(rule="readback", record=k, kind=kind, text=text_))
    if len(mot) != len(moves):
        bad(-1, "", "{} motions read from the posted files, {} planned".format(len(mot), len(moves)))
        return None
    Bi = np.linalg.inv(np.asarray(base_frame, float)) if base_frame is not None else np.eye(4)
    tcp = np.eye(4)
    keep = robot.tcp_offset
    Q = []
    try:
        for (k, r), m in zip(moves, mot):
            if m.kind == "unread":
                bad(k, r.kind, "line {}: a motion statement this reader cannot read".format(m.line))
                Q.append(np.asarray(r.data["q"], float))
                continue
            if m.kind != r.kind:
                bad(k, r.kind, "line {}: posted as a {} motion".format(m.line, "joint" if m.kind == "movej" else
                                                                       "linear"))
            q = np.asarray(m.q, float)
            want = np.asarray(r.data["q"], float)
            if q.shape != want.shape or not np.all(np.isfinite(q)) or float(np.max(np.abs(q - want))) > JOINT_TOL:
                bad(k, r.kind, "line {}: posted joints differ from the plan".format(m.line))
                Q.append(want)
                continue
            Q.append(q)
            we = r.data.get("e1")
            if dialect != "urscript" and ((we is None) != (m.e1 is None) or (
                    we is not None and abs(float(we) - float(m.e1)) > E1_TOL)):
                bad(k, r.kind, "line {}: posted E1 {} differs from the plan {}".format(m.line, m.e1, we))
            if m.pose is not None:
                t = m.tcp if m.tcp is not None else None
                if t is None:
                    t = _tcp_of(records, k)
                robot.tcp_offset = t
                d, a = _pose_err(m.pose, Bi @ robot.tcp(q))
                if d > POSE_MM or a > POSE_DEG:
                    bad(k, r.kind, "line {}: the posted target is {:.4f} mm, {:.4f} deg from where its posted joints "
                                   "put the TCP".format(m.line, d, a))
    finally:
        robot.tcp_offset = keep
    rep.lines.append("read-back: {} motions read from the posted files, joints, E1 and Cartesian targets "
                     "compared".format(len(mot)))
    return np.array(Q) if Q else None


def _tcp_of(records, k) -> np.ndarray:
    for r in reversed(records[:k]):
        if r.kind == "tool":
            return np.asarray(r.data["tcp"], float).reshape(4, 4) if r.data.get("tcp") is not None else np.eye(4)
    return np.eye(4)


# ------------------------------------------------------------------------------------------------ paths
def motion_paths(robot, rows):
    """Per row: the joint rows the controller runs it on (None: a linear move that does not solve), and per row None
    or, for a linear move, the function giving how far (m) a joint-line piece leaves the straight TCP line."""
    paths, devs = [], []
    for row in rows:
        if row["prev"] is None:
            paths.append(row["q"][None])
            devs.append(None)
            continue
        qa, qb = rows[row["prev"]]["q"], row["q"]
        if row["kind"] == "movel":
            if float(np.max(np.abs(qb - qa))) < 1e-12:
                paths.append(np.vstack([qa, qb]))
                devs.append(None)
                continue
            paths.append(M.linear_path(robot, qa, qb, row["tcp"]))
            tcp = row["tcp"]
            devs.append(lambda x, y, tcp=tcp: M.line_deviation(robot, x, y, tcp))
        else:
            n = M.joint_pieces(qa, qb)
            paths.append(np.array([qa + (qb - qa) * (i / n) for i in range(n + 1)]))
            devs.append(None)
    return paths, devs


def check_collisions(scene: Scene, robot, rows, paths, devs, tools, rep: Report, allowed: int) -> None:
    from lithocam.studio import program
    colliders: Dict[tuple, M.Collider] = {}
    hits = 0
    n_seg = 0
    for n, row in enumerate(rows):
        t = tools.get(row["tool"]) if row["tool"] else None
        wire = bool(t is not None and program.is_wire_tool(t))
        key = (row["tool"], wire)
        if key not in colliders:
            colliders[key] = M.Collider(scene, scene.bodies_for(t, row["tool"] or "", wire))
        col = colliders[key]
        Q = paths[n]
        if Q is None:
            rep.findings.append(dict(rule="collision", record=row["k"], kind=row["kind"],
                                     text="a linear move whose straight line does not solve: not proven clear"))
            continue
        ya = rows[row["prev"]]["yaw"] if row["prev"] is not None else row["yaw"]
        yb = row["yaw"]
        if not (math.isfinite(ya) and math.isfinite(yb)):
            rep.findings.append(dict(rule="collision", record=row["k"], kind=row["kind"],
                                     text="table angle not finite: not proven clear"))
            continue
        m = len(Q)
        cfg = [M.Config(Q[i], ya + (yb - ya) * (i / max(m - 1, 1))) for i in range(m)]
        res = None
        if m == 1:
            res = col.segment(cfg[0], cfg[0])
        for i in range(m - 1):
            res = col.segment(cfg[i], cfg[i + 1], dev=devs[n])
            n_seg += 1
            if res is not None:
                break
        if res is not None:
            hits += 1
            if hits <= allowed and res["state"] == "contact":
                rep.notes.append("record {}: a contact the plan states (allow_unreachable): {} with {}".format(
                    row["k"], res["body"], res["other"]))
                continue
            what = ("{} comes nearer {} than its gap {:.3f} mm (exact upper bound {:.4f} mm)".format(
                res["body"], res["other"], res["gap_mm"], res["dist_ub_mm"]) if res["state"] == "contact" else
                "{} is not proven clear of {} (gap {:.3f} mm, certified lower bound {:.4f} mm)".format(
                    res["body"], res["other"], res["gap_mm"], res["lb_mm"]))
            rep.findings.append(dict(rule="collision" if res["state"] == "contact" else "collision_unproven",
                                     record=row["k"], kind=row["kind"], text=what, at=res))
    ncfg = sum(c.n_configs for c in colliders.values())
    nex = sum(c.n_exact for c in colliders.values())
    near = [x for c in colliders.values() for x in c.near]
    rep.cost.update(collision_configs=ncfg, exact_pairs=nex, pieces=n_seg, near_pieces=len(near))
    rep.lines.append("collisions: {} motions, {} configurations, {} exact pair bounds (exactdist); every sample and "
                     "the motion between samples".format(len(rows), ncfg, nex))
    if near:
        w = min(near, key=lambda x: x["lb_mm"] - x["gap_mm"])
        rep.lines.append("NEAR: {} motion pieces proven clear only within the read-back tolerance (gap less {:g} mm), "
                         "closest {} to {} (gap {:.3f} mm, certified lower bound {:.4f} mm)".format(
                             len(near), float(program.READBACK_FK_MM), w["body"], w["other"], w["gap_mm"],
                             w["lb_mm"]))


# ------------------------------------------------------------------------------------------------ the check
def check(station, robot, records, text: Optional[str], dialect: str, unreachable_ok: int = 0, base_frame=None,
          tools=None, collisions: Optional[bool] = None) -> Report:
    """Check a posted program. `text`: the posted files joined (None: no read-back, the records' joints). `collisions`:
    whether the plan claims collision checks (None: read from the post gate's header record)."""
    rep = Report()
    t0 = time.perf_counter()
    tools = RU.tool_map(station) if tools is None else tools
    if collisions is None:
        collisions = any(r.kind == "comment" and str(r.data.get("text", "")).startswith("collision check: done")
                         for r in records)
    keep = np.asarray(robot.tcp_offset, float).copy()
    try:
        posted = check_readback(robot, records, text, dialect, base_frame, rep) if text is not None else None
        t1 = time.perf_counter()
        rows = RU.walk(station, robot, records, posted, tools)
        paths, devs = motion_paths(robot, rows)
        t2 = time.perf_counter()
        RU.check_limits(robot, station, rows, paths, _Into(rep))
        RU.check_cable(robot, station, rows, paths, _Into(rep))
        RU.check_upright(robot, station, rows, paths, _Into(rep))
        RU.check_zones(robot, station, rows, paths, _Into(rep))
        RU.check_runs(robot, station, rows, paths, _Into(rep))
        rep.lines.append("rules: limits, cable, upright and cones, zones, travel, twist and configuration, unwind")
        t3 = time.perf_counter()
        if collisions:
            scene = Scene(station, robot, station.robot)
            check_collisions(scene, robot, rows, paths, devs, tools, rep, int(unreachable_ok or 0))
            rep.notes += scene.notes
        else:
            rep.lines.append("collisions: not compared (the plan was posted without collision checks)")
        t4 = time.perf_counter()
    finally:
        robot.tcp_offset = keep
    rep.cost.update(readback_s=t1 - t0, paths_s=t2 - t1, rules_s=t3 - t2, collision_s=t4 - t3, total_s=t4 - t0,
                    motions=len(rows))
    return rep


class _Into(RU.Findings):
    """Findings written straight into a report."""

    def __init__(self, rep: Report):
        super().__init__()
        self.items = rep.findings


# ------------------------------------------------------------------------------------------------ reproducers
def findings_dir() -> Path:
    v = os.environ.get(ENV_FINDINGS)
    return Path(v) if v else _repo_root() / "qms" / "records" / "verify_findings"


def _rec_json(r) -> dict:
    def conv(v):
        if isinstance(v, np.ndarray):
            return v.tolist()
        if isinstance(v, (np.floating, np.integer, np.bool_)):
            return v.item()
        if isinstance(v, dict):
            return {k: conv(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [conv(x) for x in v]
        return v
    return {"kind": r.kind, "data": conv(dict(r.data))}


def minimal_records(records, rec_index: int) -> List:
    """The smallest record list that reproduces a finding at record `rec_index`: the tool, spindle, table and dwell
    records in force, the run of motions from the last cut before it (the twist and unwind rules need the run; at
    least the motion before), and the motion itself."""
    if rec_index < 0 or rec_index >= len(records):
        return list(records)
    mv = [k for k, r in enumerate(records[:rec_index]) if r.kind in ("movej", "movel")]
    cuts = [k for k in mv if records[k].kind == "movel" and records[k].data.get("cut")]
    start = mv[-1] if mv else rec_index
    if cuts and cuts[-1] < start:
        start = cuts[-1]
    ctx = []
    for kind in ("tool", "spindle", "table"):
        last = next((r for r in reversed(records[:start]) if r.kind == kind), None)
        if last is not None:
            ctx.append(last)
    head = [r for r in records if r.kind == "comment" and str(r.data.get("text", "")).startswith("collision check:")]
    return head[:1] + ctx + [r for r in records[start:rec_index + 1]]


def save_reproducer(station, records, rep: Report, dialect: str, text: Optional[str] = None) -> str:
    """Write the minimal reproducer of the first finding; returns its folder."""
    f = rep.findings[0]
    recs = minimal_records(records, int(f.get("record", -1)))
    payload = {"finding": f, "findings": rep.findings[:20], "dialect": dialect, "robot": station.robot,
               "records": [_rec_json(r) for r in recs], "notes": rep.notes[:20],
               "made": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    h = hashlib.sha1(json.dumps(payload["records"], sort_keys=True).encode()).hexdigest()[:10]
    d = findings_dir() / "{}_{}".format(datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S"), h)
    d.mkdir(parents=True, exist_ok=True)
    st = json.loads(station.to_json())
    pp = str(getattr(station, "part_path", "") or "")
    if pp and Path(pp).is_file():
        shutil.copy(pp, d / Path(pp).name)
        st["part_path"] = Path(pp).name
    payload["station"] = st
    if f.get("rule") == "readback" and text is not None:
        (d / "posted.txt").write_text(text, encoding="utf-8")
    (d / "reproducer.json").write_text(json.dumps(payload, indent=1, default=str), encoding="utf-8")
    return str(d)


def replay(folder) -> Report:
    """Run the checker again on a saved reproducer (the records' joints; no read-back unless posted.txt is there)."""
    from lithocam import post
    from lithocam.studio import program
    d = Path(folder)
    payload = json.loads((d / "reproducer.json").read_text(encoding="utf-8"))
    st = payload["station"]
    if st.get("part_path") and not Path(st["part_path"]).is_absolute():
        st["part_path"] = str(d / st["part_path"])
    station = program.Station.from_json(json.dumps(st))
    robot = program.load_robot(station.robot)
    recs = [post.Rec(r["kind"], r["data"]) for r in payload["records"]]
    text = (d / "posted.txt").read_text(encoding="utf-8") if (d / "posted.txt").exists() else None
    return check(station, robot, recs, text, payload["dialect"])


def run_post(station, robot, records, files, dialect: str, unreachable_ok: int = 0, base_frame=None,
             tools=None) -> Report:
    """The post gate's call: check, and save a reproducer when anything is found (the caller refuses the post)."""
    text = "".join(files) if files is not None else None
    rep = check(station, robot, records, text, dialect, unreachable_ok, base_frame, tools)
    if rep.findings:
        try:
            rep.reproducer = save_reproducer(station, records, rep, dialect, text)
        except OSError as e:
            rep.notes.append("reproducer not saved: {}".format(e))
    return rep
