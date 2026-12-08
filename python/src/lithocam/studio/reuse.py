# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""W4, the incremental closure (owner plan 2026-12-03): planned pieces are kept between closure rounds and reused when
every input of the piece is the same.

Two levels share one store (a folder of files, so worker processes and later rounds see the same entries):

* A ladder piece (planner.ladder: a run of whole chains, a few hundred rungs, with its joints, the collision checks of
  the nodes on the path and the seed it starts from). Key: the rung poses (bytes), seed, table angles, ladder
  options, the node cost, the cell (cell_key: station without its programs, tools, robot, part, collision model),
  the cell's scene (tool mode, cutter, body clearances, table angle or placement), the wrist window the backend
  carries, the LITHOCAM_* switches that change results and the code stamp (every lithocam .py file and the core).
  A floor pixel that changes a piece changes its rungs, so that piece misses and the others hit; a piece whose seed
  changes (the piece before it ended elsewhere) misses too. The stone model is not read by the ladder of a roughing
  step (no stock guard on it); a backend that is not one of the known kinds has no key and is never reused.
* A step plan of a roughing step (program._plan_cl of statue_rough and statue_rest_rough): every argument of the call,
  the setups text with its floors included. Reused when the whole step is unchanged, e.g. the roughing steps in a
  rest round.

* A planned link (W4b, _Links.plan -> linkplan.plan_link): both joint ends, table angles and scene, every link option
  (seed and engine included; a tier 3 on wall time or on a non-seeded engine has no key), the robot and its tool, the
  backend fingerprint (a stock guard adds the hash of its stone model) and the code. A refused link is stored as
  refused with its typed cause. A link memory (reuse_links) is shared state: no key, planned.
* A step stage (W4b: reach filter, check_plain_moves, shorten_exits, rough_end_check, split_unfollowed, first_causes):
  the exact inputs (moves, joints, oks, table angles, parameters with the setups' floors, the stone models of both
  guards hashed whole) and the code. What a stage changes in place and appends (messages, errors) is stored with its
  value and put back on a hit. A changed stone model changes only the keys of the stages that read it.

* A whole setup (plan_setup, 2026-12-05: one statue_rough setup or one statue_rest_rough step): every input but the
  other setups' text: the code, switches, cell, robot, tool, the step's parameters without the setups text, the
  setup's own line (floor hash in it) and the number of setups, the moves after the reach filter and its record,
  the entry joints, the frames and the link settings (setup_fields). The stone the setup starts from enters as
  what the stored plan READ of it: while it is planned, stock_guard.READS records per stone model the bound-grid
  blocks and the stone boxes its queries read; a lookup compares the current model there (values and hot flags of
  the bound grid, the stone nodes of the boxes). A stone change elsewhere leaves the setup reused: its queries
  read the same values, so the same deterministic plan follows. A model read in a way the record cannot place is
  compared whole.

Never reuse on a partial key: a key that cannot be built is None and the piece is planned. The reuse-equals-fresh
guard replans a deterministic sample of the hits fresh (GUARD_EVERY, an EXAMPLE share) and compares; a difference
writes DISABLED.json (typed CLOSURE_REUSE_MISMATCH) and the run plans everything fresh from then on.

Switch: configure(folder) (close_loop(reuse=True) does it) or LITHOCAM_REUSE=<folder>; off otherwise."""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import pickle
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Optional

import numpy as np

ENV = "LITHOCAM_REUSE"
MISMATCH_CODE = "CLOSURE_REUSE_MISMATCH"
GUARD_EVERY = 8              # EXAMPLE share: one reused piece in 8 (by key) is planned fresh and compared
MIN_SECONDS = 0.05           # EXAMPLE: a piece that planned faster than this is not stored (the file costs more)
CLOCK = {"plan_s", "seconds", "attempts", "t3", "solve_s", "tier3_s"}     # measured wall time: not part of a plan
# switches that change where and how fast a plan is made, or what is measured, never the plan: left out of the keys
# (the statue benchmark 2026-12-05 replanned every setup because LITHOCAM_STAGE_DIR named each run's own folder)
SKIP_FLAGS = {ENV, ENV + "_GUARD_EVERY", "LITHOCAM_WORKERS", "LITHOCAM_THREADS", "LITHOCAM_GUARD_THREADS",
              "LITHOCAM_PLAN_CACHE", "LITHOCAM_REUSE_MIN_SECONDS", "LITHOCAM_STAGE_DIR", "LITHOCAM_STAGE_PERIOD",
              "LITHOCAM_DECISIONS", "LITHOCAM_WORKER_THREADS", "LITHOCAM_GPU_CLEAR_PROCS",
              "LITHOCAM_GPUSVC_ADDR", "LITHOCAM_GPUSVC_KEY", "LITHOCAM_WORKER_PRIORITY", "LITHOCAM_WORKER_RESERVE_MB",
              "LITHOCAM_WORKER_DEFAULT", "LITHOCAM_GPU_SERVICE_TIMEOUT_S", "LITHOCAM_GPU_CLEAR_RESERVE_MB",
              "LITHOCAM_GPU_MIN_GIB", "LITHOCAM_GPU_DEVICE"}

STATE: dict = {"dir": None, "round": 0, "guard_every": None, "min_s": None, "bypass": 0, "stamp": None, "cell_key": None,
         "levels": None}
LEVELS = ("ladder", "step", "link", "stage")      # what the store holds; configure(levels=...) narrows it (tests)


# ------------------------------------------------------------------------------------------------ switch
def configure(folder, round_tag: int = 0, guard_every: Optional[int] = None, min_seconds: Optional[float] = None,
              levels=None):
    """Turn reuse on with the store in `folder` (made when missing). Returns the previous configuration."""
    prev = config()
    d = Path(folder)
    d.mkdir(parents=True, exist_ok=True)
    STATE.update(dir=str(d), round=int(round_tag), guard_every=guard_every, min_s=min_seconds,
                 levels=None if levels is None else tuple(levels))
    return prev


def set_round(n: int) -> None:
    STATE["round"] = int(n)


def off() -> None:
    STATE.update(dir=None)


def config() -> Optional[dict]:
    """The configuration a worker adopts (plain data), or None when reuse is off here."""
    d = _dir()
    if d is None:
        return None
    return {"dir": str(d), "round": STATE["round"], "guard_every": STATE["guard_every"], "min_s": STATE["min_s"],
            "cell_key": STATE.get("cell_key"), "levels": STATE.get("levels")}


def adopt(cfg: Optional[dict]) -> None:
    """A worker's start of a job: the parent's configuration, or off."""
    if not cfg:
        STATE.update(dir=None, cell_key=None)
        return
    STATE.update(dir=cfg["dir"], round=int(cfg.get("round", 0)), guard_every=cfg.get("guard_every"),
                 min_s=cfg.get("min_s"), cell_key=cfg.get("cell_key"), levels=cfg.get("levels"))


def _dir() -> Optional[Path]:
    if STATE["bypass"]:
        return None
    v = STATE["dir"] or os.environ.get(ENV, "").strip()
    if not v or v.lower() in ("0", "off", "false", "no"):
        return None
    d = Path(v)
    if (d / "DISABLED.json").exists():
        return None
    return d


def folder() -> Optional[Path]:
    return _dir()


def _level(name: str) -> Optional[Path]:
    """The store folder when this level (ladder, step, link, stage) is on, else None."""
    d = _dir()
    if d is None:
        return None
    lv = STATE.get("levels")
    return d if lv is None or name in lv else None


def disabled(folder_) -> Optional[dict]:
    """The typed diagnostic that turned reuse off in this store, or None."""
    f = Path(folder_) / "DISABLED.json"
    try:
        return json.loads(f.read_text()) if f.exists() else None
    except (OSError, ValueError):
        return {"code": MISMATCH_CODE, "message": "unreadable DISABLED.json"}


@contextmanager
def bypass():
    """Everything inside plans fresh (no lookup, no store)."""
    STATE["bypass"] += 1
    try:
        yield
    finally:
        STATE["bypass"] -= 1


def _guard_every() -> int:
    v = STATE["guard_every"] or os.environ.get(ENV + "_GUARD_EVERY")
    return max(int(v), 1) if v else GUARD_EVERY


def _min_s() -> float:
    v = STATE["min_s"]
    if v is None:
        v = os.environ.get("LITHOCAM_REUSE_MIN_SECONDS")
    return MIN_SECONDS if v in (None, "") else float(v)


def _sampled(key: str) -> bool:
    return int(key[:8], 16) % _guard_every() == 0


# ------------------------------------------------------------------------------------------------ digests
def _upd(h, v, depth=0) -> None:
    if depth > 40:
        raise ValueError("too deep")
    if v is None:
        h.update(b"N")
    elif isinstance(v, (bool, np.bool_)):
        h.update(b"B1" if v else b"B0")
    elif isinstance(v, (int, np.integer)):
        h.update(b"I" + str(int(v)).encode() + b";")
    elif isinstance(v, (float, np.floating)):
        h.update(b"F" + float(v).hex().encode() + b";")
    elif isinstance(v, str):
        b = v.encode("utf-8", "replace")
        h.update(b"S" + str(len(b)).encode() + b":" + b)
    elif isinstance(v, bytes):
        h.update(b"Y" + str(len(v)).encode() + b":" + v)
    elif isinstance(v, np.ndarray):
        a = np.ascontiguousarray(v)
        h.update(b"A" + a.dtype.str.encode() + str(a.shape).encode() + a.tobytes())
    elif isinstance(v, (list, tuple)):
        h.update(b"L" + type(v).__name__.encode() + str(len(v)).encode() + b"[")
        for x in v:
            _upd(h, x, depth + 1)
        h.update(b"]")
    elif isinstance(v, (set, frozenset)):
        _upd(h, sorted(v, key=repr), depth + 1)
    elif isinstance(v, dict):
        h.update(b"D" + str(len(v)).encode() + b"{")
        for k, x in dict.items(v):
            _upd(h, k, depth + 1)
            _upd(h, x, depth + 1)
        h.update(b"}")
    elif dataclasses.is_dataclass(v) and not isinstance(v, type):
        h.update(b"C" + type(v).__name__.encode() + b"(")
        for f in dataclasses.fields(v):
            if f.name in CLOCK:
                continue
            h.update(f.name.encode() + b"=")
            _upd(h, getattr(v, f.name), depth + 1)
        h.update(b")")
    elif hasattr(v, "__dict__") and not callable(v):
        h.update(b"O" + type(v).__name__.encode() + b"(")
        for k in sorted(vars(v)):
            if k in CLOCK or k.startswith("__"):
                continue
            h.update(k.encode() + b"=")
            _upd(h, vars(v)[k], depth + 1)
        h.update(b")")
    elif callable(v):
        raise ValueError("a callable has no digest")
    else:
        h.update(b"R" + type(v).__name__.encode() + repr(v).encode())


def digest(v) -> str:
    """Exact digest of a plain value, array, list, dict, dataclass or object (wall-clock fields left out)."""
    h = hashlib.sha1()
    _upd(h, v)
    return h.hexdigest()


def _moves_digest(h, moves) -> None:
    h.update(b"M" + str(len(moves)).encode())
    for m in moves:
        h.update(str(m[0]).encode() + b"|")
        for it in m[1:]:
            if isinstance(it, np.ndarray) or (isinstance(it, (list, tuple)) and it and
                                              all(isinstance(x, (int, float, np.floating, np.integer)) for x in it)):
                h.update(np.asarray(it, float).tobytes())
            else:
                _upd(h, it)


# ------------------------------------------------------------------------------------------------ keys
def code_stamp() -> str:
    """Hash of every lithocam .py file and the core module's file (size and time)."""
    if STATE["stamp"] is None:
        h = hashlib.sha1()
        root = Path(__file__).resolve().parents[1]
        for f in sorted(root.rglob("*.py")):
            h.update(str(f.relative_to(root)).encode())
            h.update(f.read_bytes())
        try:
            from .core import lc
            st = Path(lc.__file__).stat()
            h.update("{}:{}".format(st.st_size, st.st_mtime_ns).encode())
        except Exception:   # noqa: BLE001 - no core: the Python files alone
            pass
        STATE["stamp"] = h.hexdigest()
    return STATE["stamp"]


def flags_key() -> str:
    return json.dumps(sorted((k, v) for k, v in os.environ.items() if k.startswith("LITHOCAM_") and k not in SKIP_FLAGS))


def cell_key(station, robot, tools, part) -> str:
    """The cell and what is checked in it: the station without its programs, the tools, the robot, the part, the
    collision model and the code. The programs rewrite every round (floors in their text) and do not build a cell."""
    from ..worker.fingerprint import robot_fingerprint, tool_fingerprint
    from .program import CELLS, COLLISION_MODEL
    d = {f.name: getattr(station, f.name) for f in dataclasses.fields(station) if f.name not in ("programs",)}
    h = hashlib.sha1()
    h.update(json.dumps(d, sort_keys=True, default=str).encode("utf-8"))
    h.update(json.dumps({t: tool_fingerprint(x) for t, x in sorted(tools.items())}).encode())
    h.update(robot_fingerprint(robot).encode())
    h.update(str(CELLS).encode() + COLLISION_MODEL.encode() + str(station.robot).encode())
    tris = part[0] if isinstance(part, (tuple, list)) else part
    h.update(np.ascontiguousarray(np.asarray(tris, float)).tobytes() if tris is not None else b"nopart")
    h.update(code_stamp().encode())
    return h.hexdigest()


def attach(backend, key: Optional[str]) -> None:
    """Name the cell of `backend` (the parent's backend, or a worker's) so its fingerprints can be built."""
    STATE["cell_key"] = key
    be = backend
    while be is not None and "_inner" in getattr(be, "__dict__", {}) and "_run" in be.__dict__:
        be = be.__dict__["_inner"]
    if be is not None and key is not None:
        try:
            be.__dict__["_reuse_cell_key"] = key
        except Exception:   # noqa: BLE001 - not attachable: no key, no reuse
            pass


def _cached_digest(obj, tag: str, fn) -> Optional[str]:
    """fn() hashed once per object (an object whose digest cannot be built has none: None, never reused). Used for
    the objects that are built once and not changed afterwards (stone models, mesh covers)."""
    try:
        got = obj.__dict__.get(tag)
    except AttributeError:
        got = None
    if got is not None:
        return got or None
    h = hashlib.sha1()
    try:
        fn(h)
        out = h.hexdigest()
    except Exception:   # noqa: BLE001 - not hashable: not known
        out = ""
    try:
        obj.__dict__[tag] = out
    except Exception:   # noqa: BLE001
        pass
    return out or None


def model_digest(m) -> Optional[str]:
    """Digest of a stock.StockModel: every field its answers read (the stone nodes, the part split, the swept boxes,
    the joined free cubes, the blank clip, the grid). It changes whenever the stock or a floor changes the stone."""
    def build(h):
        _upd(h, ["model", np.asarray(m.origin, float), float(m.cell), float(m.band), float(m.allowance), str(m.source)])
        for name in ("stone", "stone_all", "part_inside", "_part_mark"):
            a = getattr(m, name, None)
            _upd(h, None if a is None else [name, np.asarray(a).shape, np.packbits(np.asarray(a, bool)).tobytes()])
        _upd(h, ["swept", m.swept])
        _upd(h, ["cuts", m.cuts])
        _upd(h, ["blank", m.blank])
        part = getattr(m, "part", None)
        _upd(h, ["part", None if part is None else {k: v for k, v in vars(part).items() if not callable(v)}])
    return _cached_digest(m, "_reuse_digest", build)


def _static_guard_digest(g) -> Optional[str]:
    """What a StockGuard is built from and does not change afterwards."""
    from ..worker.fingerprint import robot_fingerprint

    def build(h):
        md = model_digest(g.model)
        if md is None:
            raise ValueError("no model digest")
        _upd(h, [type(g).__name__, md, g.work, g.F, float(g.yaw0), sorted(g.clearance.items()),
                 [tuple(s) for s in g.stack], g._t, g._r, g._need, g._body,
                 None if g.arm is None else [g._arm_p, g._arm_r, g._arm_l, g.arm.links],
                 getattr(g, "_cut", None), getattr(g, "cut_clearance", None), getattr(g, "cut_radius", None),
                 getattr(g, "cut_flute", None), float(g.SWEPT_MM), float(g.SWEPT_DEG), int(g.SWEPT_MAX),
                 float(g.ARM_STEP_MM), float(g.ARM_MOVE_MM), robot_fingerprint(g.robot)])
        for ln, cov in sorted(g._mesh.items()):         # a cover is shared by every guard: hashed once
            _upd(h, [ln, _cached_digest(cov, "_reuse_cover", lambda hc, c=cov: _upd(hc, dict(vars(c))))])
    return _cached_digest(g, "_reuse_static", build)


def guard_fp(h, g) -> bool:
    """Add a studio.stock_guard.StockGuard (or RoughStoneGuard) to the digest `h`; False when not fully known."""
    sd = _static_guard_digest(g)
    if sd is None:
        return False
    km = STATE.get("key_models")
    if km is not None:                     # a key that binds this stone model whole (see _keyed)
        km.append(g.model)
    _upd(h, ["guard", sd, g._placed_yaw, g.engage, g.engage_why, float(g._pad), float(g.arm_pad),
             np.asarray(g.robot.tcp_offset, float)])
    return True


def backend_fp(be, cl_scene=None) -> Optional[str]:
    """Digest of what a collision backend answers with, or None when that is not fully known (never reused).
    cl_scene=(work, yaw): the cell as program._cl_backend_state leaves it, which a cutter-location step's plan
    calls before it reads the cell (spindle tool mode, the part or the table at the step's angle): the mode, part
    placement and table angle an earlier step left are not the plan's inputs (whole-setup key, plan_setup)."""
    from .planner import CellBackend
    from .stock_guard import StockGuard
    top = be
    h = hashlib.sha1()
    for _ in range(8):
        if be is None:
            return None
        d = getattr(be, "__dict__", {})
        if "_inner" in d and "_run" in d:                      # studio.parallel.PooledBackend
            be = d["_inner"]
            continue
        if isinstance(be, StockGuard):                         # the stone present checked (stone model hashed)
            if not guard_fp(h, be):
                return None
            be = d["inner"]
            continue
        if "inner" in d and "mm" in d and "robot" in d and "_run" not in d:   # toolchange.LengthToleranceGuard
            _upd(h, ["length_guard", float(d["mm"])])
            be = d["inner"]
            continue
        if "_wb_orig" in d:                                    # studio.posture.limited_backend view
            wc = d["_wb_cell"].__dict__
            _upd(h, np.asarray(wc["limits"], float))
            _upd(h, wc["_ws"])
            be = d["_wb_orig"]
            continue
        break
    else:
        return None
    if type(be) is not CellBackend:
        return None
    key = be.__dict__.get("_reuse_cell_key")
    if not key:
        return None
    try:
        cell = be.cell
        sc = {"cell_key": key, "tool_mode": getattr(be, "_tool_mode", None), "wraps": be.wraps,
              "table_axis": bool(be.table_axis), "has_part": be.has_part, "part_convex": be.part_convex,
              "prefilter": be.prefilter, "cutter": be.cutter_state() if hasattr(be, "cutter_state") else None,
              "wire_d": getattr(cell, "wire_diameter_m", None),
              "clr": sorted((list(k), v) for k, v in getattr(cell, "body_clearance", {}).items()),
              "extra": sorted(getattr(cell, "stock_extra_mm", {}).items()),
              "e1": float(be.e1) if be.table_axis else None,
              "placed": None if getattr(be, "_placed", None) is None else np.asarray(be._placed, float)}
        if cl_scene is not None and getattr(top, "checks_collision", False):
            work, yaw = np.asarray(cl_scene[0], float), float(cl_scene[1])
            if hasattr(top, "set_tool_mode"):
                sc["tool_mode"] = "spindle"
            if be.table_axis:
                sc["e1"] = yaw
            elif be.has_part:                  # CellBackend.place_part: the part turned to yaw about the work origin
                c, s = math.cos(yaw), math.sin(yaw)
                T = np.eye(4)
                T[:3, :3] = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
                T[:3, 3] = work[:3, 3]
                sc["placed"] = T
            STATE["cell_parts"] = {k: digest(v) for k, v in sc.items()}     # named in a why (plan_setup)
        _upd(h, sc)
    except Exception:   # noqa: BLE001 - not readable: not known
        return None
    return h.hexdigest()


def ladder_key(rungs, backend, seed, max_step, check_collision, ext, ext_seed, ext_max_step, ext_weight, node_cost,
               branches) -> Optional[str]:
    fp = backend_fp(backend)
    if fp is None:
        return None
    nck = None
    if node_cost is not None:
        nck = getattr(node_cost, "reuse_key", None)
        if nck is None:
            return None
    h = hashlib.sha1()
    for s in ("ladder", code_stamp(), flags_key(), fp):
        h.update(s.encode())
    try:
        _upd(h, [None if seed is None else np.asarray(seed, float), float(max_step), bool(check_collision),
                 None if ext_seed is None else float(ext_seed), float(ext_max_step), float(ext_weight), nck,
                 None if branches is None else [int(b) for b in branches]])
        h.update(str(len(rungs)).encode())
        for k, r in enumerate(rungs):
            a = np.asarray(r, float) if isinstance(r, np.ndarray) else np.asarray([np.asarray(T, float) for T in r],
                                                                                  float)
            h.update(str(a.shape).encode() + np.ascontiguousarray(a).tobytes())
            if ext is not None:
                h.update(np.asarray(ext[k], float).tobytes())
        h.update(b"ext" if ext is not None else b"noext")
    except Exception:   # noqa: BLE001 - not hashable: not known
        return None
    return h.hexdigest()


def step_key(i, p, label, moves, F, wk, q, robot, backend, links, work, yaw, table_mode, max_feed_points,
             tool) -> Optional[str]:
    fp = backend_fp(backend)
    if fp is None or links.memory is not None:
        return None
    from ..worker.fingerprint import robot_fingerprint, tool_fingerprint
    h = hashlib.sha1()
    try:
        for s in ("step", code_stamp(), flags_key(), fp, robot_fingerprint(robot),
                  "" if tool is None else tool_fingerprint(tool)):
            h.update(s.encode())
        _upd(h, [int(i), p, label, np.asarray(F, float), np.asarray(wk, float), np.asarray(q, float),
                 np.asarray(work, float), float(yaw), table_mode, int(max_feed_points),
                 np.asarray(robot.tcp_offset, float), int(robot.dof), links.cfg, links.tiers, links.guard,
                 links.clearance, links.tool_ext_mm, links.on])
        _moves_digest(h, moves)
    except Exception:   # noqa: BLE001
        return None
    return h.hexdigest()


def _robot_part(h, robot) -> None:
    from ..worker.fingerprint import robot_fingerprint
    h.update(robot_fingerprint(robot).encode())
    _upd(h, [np.asarray(robot.tcp_offset, float), int(robot.dof)])


def link_key(robot, backend, qa, qb, scene, opt) -> Optional[str]:
    """Key of one planned link (linkplan.plan_link): both joint ends, the table angles and scene (scene), every link
    option (seed and engine included), the robot with its tool, the backend's fingerprint (cell, cutter, clearances,
    the stone model hash when a stock guard wraps it) and the code. None (planned fresh) when anything the answer
    depends on is not known: a link memory (state shared between the links of a step), a tier 3 that runs on wall
    time or on an engine that is not the seeded numpy one."""
    if getattr(opt, "memory", None) is not None:
        return None
    tiers = tuple(int(t) for t in opt.tiers)
    if any(t in (3, 5) for t in tiers) and (str(opt.tier3_budget) != "extends" or str(opt.engine) != "rrtc"):
        return None
    fp = backend_fp(backend)
    if fp is None:
        return None
    h = hashlib.sha1()
    try:
        for s in ("link", code_stamp(), flags_key(), fp):
            h.update(s.encode())
        _robot_part(h, robot)
        _upd(h, [np.asarray(qa, float), np.asarray(qb, float), scene, opt])
    except Exception:   # noqa: BLE001 - not hashable: not known
        return None
    return h.hexdigest()


def moves_digest_of(moves) -> str:
    h = hashlib.sha1()
    _moves_digest(h, moves)
    return h.hexdigest()


def stage_key(kind: str, robot, backends, *parts, moves=None) -> Optional[str]:
    """Key of a step stage (end checks, exit shortening, reach filter): the stage name, the code, the robot with its
    tool when given, the fingerprint of every backend/guard it reads (all must be known) and its exact inputs."""
    h = hashlib.sha1()
    try:
        for s in ("stage", kind, code_stamp(), flags_key()):
            h.update(s.encode())
        if robot is not None:
            _robot_part(h, robot)
        for be in backends:
            fp = backend_fp(be)
            if fp is None:
                return None
            h.update(fp.encode())
        _upd(h, list(parts))
        if moves is not None:
            _moves_digest(h, moves)
    except Exception:   # noqa: BLE001
        return None
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------ store
def _path(d: Path, key: str) -> Path:
    return d / key[:2] / (key + ".pkl")


def _get(d: Path, key: str):
    f = _path(d, key)
    try:
        raw = f.read_bytes()
    except OSError:
        return None
    try:
        e = pickle.loads(raw)
        if e["key"] != key or hashlib.sha1(e["payload"]).hexdigest() != e["sha"]:
            raise ValueError("checksum")
        return pickle.loads(e["payload"]), float(e["seconds"])
    except Exception:   # noqa: BLE001 - a damaged file is a miss
        _note(d, "damaged", key=key[:12])
        try:
            f.unlink()
        except OSError:
            pass
        return None


def _put(d: Path, key: str, obj, seconds: float) -> None:
    payload = pickle.dumps(obj, protocol=5)
    e = {"key": key, "sha": hashlib.sha1(payload).hexdigest(), "payload": payload, "seconds": float(seconds)}
    f = _path(d, key)
    try:
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(".{}.tmp".format(os.getpid()))
        tmp.write_bytes(pickle.dumps(e, protocol=5))
        os.replace(tmp, f)
    except OSError:
        pass


def _note(d: Path, kind: str, **kw) -> None:
    try:
        ev = d / "events"
        ev.mkdir(exist_ok=True)
        with open(ev / "{}.jsonl".format(os.getpid()), "a") as fh:
            fh.write(json.dumps(dict(kind=kind, round=STATE["round"], **kw)) + "\n")
    except OSError:
        pass


def report(folder_, rnd: int) -> dict:
    """What the round reused and replanned (all processes): pieces, steps, the seconds saved (an ESTIMATE: the
    seconds the stored pieces took when they were planned), the guard's checks."""
    out = {"pieces_reused": 0, "pieces_replanned": 0, "steps_reused": 0, "steps_replanned": 0,
           "links_reused": 0, "links_replanned": 0, "stages_reused": 0, "stages_recomputed": 0,
           "seconds_saved_estimate": 0.0, "guard_checked": 0, "guard_mismatch": 0, "damaged": 0,
           "steps_reused_stone_changed_outside": 0, "setups_replanned_why": {}}
    by_stage: dict = {}
    ev = Path(folder_) / "events"
    if ev.is_dir():
        for f in ev.glob("*.jsonl"):
            for line in f.read_text().splitlines():
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if r.get("round") != rnd:
                    continue
                k = r["kind"]
                if k == "ladder_hit":
                    out["pieces_reused"] += 1
                    out["seconds_saved_estimate"] += float(r.get("saved", 0.0))
                elif k == "ladder_miss":
                    out["pieces_replanned"] += 1
                elif k == "step_hit":
                    out["steps_reused"] += 1
                    out["pieces_reused"] += int(r.get("pieces", 0))
                    out["seconds_saved_estimate"] += float(r.get("saved", 0.0))
                    if r.get("outside"):
                        out["steps_reused_stone_changed_outside"] += 1
                elif k == "step_miss":
                    out["steps_replanned"] += 1
                    w = str(r.get("why") or "not recorded")
                    out["setups_replanned_why"][w] = out["setups_replanned_why"].get(w, 0) + 1
                elif k == "link_hit":
                    out["links_reused"] += 1
                    out["seconds_saved_estimate"] += float(r.get("saved", 0.0))
                elif k == "link_miss":
                    out["links_replanned"] += 1
                elif k == "stage_hit":
                    out["stages_reused"] += 1
                    out["seconds_saved_estimate"] += float(r.get("saved", 0.0))
                    by_stage.setdefault(r.get("what", "?"), [0, 0])[0] += 1
                elif k == "stage_miss":
                    out["stages_recomputed"] += 1
                    by_stage.setdefault(r.get("what", "?"), [0, 0])[1] += 1
                elif k == "guard_ok":
                    out["guard_checked"] += 1
                elif k == "guard_bad":
                    out["guard_mismatch"] += 1
                elif k == "damaged":
                    out["damaged"] += 1
    out["seconds_saved_estimate"] = round(out["seconds_saved_estimate"], 1)
    out["stages"] = {k: {"reused": v[0], "recomputed": v[1]} for k, v in sorted(by_stage.items())}
    out["guard_every"] = _guard_every()
    out["guard_share_note"] = "1 in {} reused pieces replanned fresh (EXAMPLE share)".format(_guard_every())
    dis = disabled(folder_)
    if dis:
        out["disabled"] = dis
    return out


def _mismatch(d: Path, what: str, key: str, stored, fresh) -> None:
    rec = {"code": MISMATCH_CODE, "severity": "warning", "what": what, "key": key,
           "message": "a reused {} differs from the same {} planned fresh: reuse is off for this run".format(what, what),
           "stored": digest(stored), "fresh": digest(fresh)}
    _note(d, "guard_bad", what=what, key=key[:12])
    try:
        with open(d / "DISABLED.json", "x") as fh:
            json.dump(rec, fh, indent=1)
    except OSError:
        pass


def _keyed(fn):
    """(fn(), stone models its key binds whole). While a setup is planned with its stone reads recorded
    (plan_setup), a stored piece, link or stage whose key binds a stone model is planned fresh instead: a hit would
    skip the reads it stands for, and the setup's record would miss them."""
    prev = STATE.get("key_models")
    STATE["key_models"] = []
    try:
        v = fn()
    finally:
        ms = STATE["key_models"]
        STATE["key_models"] = prev
    if prev is not None:
        prev.extend(ms)
    return v, ms


def _recording() -> bool:
    from . import stock_guard as SG
    return SG.READS is not None


# ------------------------------------------------------------------------------------------------ the hooks
def ladder_call(solve, rungs, backend, seed, max_step, check_collision, ext, ext_seed, ext_max_step, ext_weight,
                node_cost, branches):
    """planner.ladder through the store. `solve()` plans the piece."""
    d = _level("ladder")
    key, kms = (None, []) if d is None else _keyed(lambda: ladder_key(
        rungs, backend, seed, max_step, check_collision, ext, ext_seed, ext_max_step, ext_weight, node_cost, branches))
    if key is None:
        return solve()
    t0 = time.perf_counter()
    got = None if kms and _recording() else _get(d, "l" + key)
    if got is not None:
        res, secs = got
        if _sampled(key):
            fresh = solve()
            if digest(fresh) != digest(res):
                _mismatch(d, "ladder piece", key, res, fresh)
            else:
                _note(d, "guard_ok", what="ladder")
                _note(d, "ladder_hit", saved=0.0)
            return fresh
        _note(d, "ladder_hit", saved=max(secs - (time.perf_counter() - t0), 0.0))
        STATE["pieces"] = STATE.get("pieces", 0) + 1
        return res
    t0 = time.perf_counter()
    res = solve()
    dt = time.perf_counter() - t0
    STATE["pieces"] = STATE.get("pieces", 0) + 1
    _note(d, "ladder_miss", seconds=round(dt, 3))
    if dt >= _min_s():
        _put(d, "l" + key, res, dt)
    return res


def _link_view(res) -> list:
    """A planned link as the plan reads it: everything but the wall-clock measurements (attempts keep the tier, the
    outcome and the reason; their seconds and tier-3 timings are measurements)."""
    return [res.ok, res.tier, res.engine, res.waypoints, res.kinds, res.e1, res.index_at, res.samples,
            res.samples_e, res.checks, res.motion_s, res.times, res.reason, res.failure, res.contact, res.tried,
            res.used, [(a.get("tier"), a.get("ok"), a.get("reason")) for a in res.attempts]]


def link_call(solve, robot, backend, qa, qb, scene, opt):
    """linkplan.plan_link through the store (a refused link is stored as refused, with its typed cause). `solve()`
    plans the link. A reused link comes back with its planning time set to the lookup's."""
    d = _level("link")
    key, kms = (None, []) if d is None else _keyed(lambda: link_key(robot, backend, qa, qb, scene, opt))
    if key is None:
        return solve()
    t0 = time.perf_counter()
    got = None if kms and _recording() else _get(d, "k" + key)
    if got is not None:
        res, secs = got
        if _sampled(key):
            fresh = solve()
            if digest(_link_view(fresh)) != digest(_link_view(res)):
                _mismatch(d, "link", key, _link_view(res), _link_view(fresh))
            else:
                _note(d, "guard_ok", what="link")
                _note(d, "link_hit", saved=0.0)
            return fresh
        _note(d, "link_hit", saved=max(secs - (time.perf_counter() - t0), 0.0))
        # what plan_link leaves behind on the backend: the part placed at the goal angle (_Checker.restore)
        if backend is not None and getattr(backend, "checks_collision", False) and \
                not bool(getattr(backend, "table_axis", False)) and hasattr(backend, "place_part"):
            backend.place_part(scene.work, float(scene.e_goal))
        res.plan_s = time.perf_counter() - t0
        return res
    t0 = time.perf_counter()
    res = solve()
    dt = time.perf_counter() - t0
    _note(d, "link_miss", seconds=round(dt, 3))
    if dt >= _min_s():
        _put(d, "k" + key, res, dt)
    return res


def _before(muts) -> list:
    return [list(c) if isinstance(c, list) else np.array(c, copy=True) for c in muts]


def _delta(before, muts, effects, marks):
    """What a stage changed in place: per list the {index: new element}, per array the whole array when it changed,
    per effect list the elements it appended. None when a list changed length (not stored)."""
    out = []
    for b, c in zip(before, muts):
        if isinstance(c, list):
            if len(c) != len(b):
                return None
            out.append({i: c[i] for i in range(len(c)) if c[i] is not b[i]})
        else:
            out.append(None if b.shape == c.shape and b.tobytes() == c.tobytes() else np.array(c))
    return {"muts": out, "effects": [list(e[m:]) for e, m in zip(effects, marks)]}


def _restore(delta, muts, effects) -> None:
    for c, v in zip(muts, delta["muts"]):
        if v is None:
            continue
        if isinstance(c, list):
            for i, x in v.items():
                c[i] = x
        else:
            c[...] = v
    for e, add in zip(effects, delta["effects"]):
        e.extend(add)


def stage(kind: str, key_fn, compute, muts=(), effects=()):
    """A step stage through the store. `key_fn()` builds the key (None or an error: compute). `compute()` runs it and
    returns its value; `muts`: the lists and arrays it changes in place; `effects`: lists it appends to (messages,
    errors). A hit puts the stored changes back and returns the stored value; the guard (1 in GUARD_EVERY by key)
    computes it fresh and compares the value, the changes and the appends by digest."""
    d = _level("stage")
    if d is None:
        return compute()
    try:
        key, kms = _keyed(key_fn)
    except Exception:   # noqa: BLE001 - not buildable: not known
        key, kms = None, []
    if key is None:
        return compute()
    got = None if kms and _recording() else _get(d, "e" + key)

    def run():
        b, m = _before(muts), [len(e) for e in effects]
        t0 = time.perf_counter()
        val = compute()
        return val, _delta(b, muts, effects, m), time.perf_counter() - t0
    if got is not None:
        pkg, secs = got
        if _sampled(key):
            val, dl, _dt = run()
            same = dl is not None and digest([val, dl]) == digest([pkg["val"], pkg["delta"]])
            if not same:
                _mismatch(d, "stage " + kind, key, [pkg["val"], pkg["delta"]], [val, dl])
            else:
                _note(d, "guard_ok", what=kind)
                _note(d, "stage_hit", what=kind, saved=0.0)
            return val
        _restore(pkg["delta"], muts, effects)
        _note(d, "stage_hit", what=kind, saved=secs)
        return pkg["val"]
    val, dl, dt = run()
    _note(d, "stage_miss", what=kind, seconds=round(dt, 3))
    if dl is not None and dt >= _min_s():
        _put(d, "e" + key, {"val": val, "delta": dl}, dt)
    return val


def plan_step(compute, args: dict, msgs: list, links):
    """program._plan_cl of a roughing step through the store. `compute()` plans it in this process (messages to
    `msgs`, errors to links.errors). Returns (plan, side, hit): the plan as a worker returns it (msgs, errors, refused,
    t3 set on the plan) on a hit, `side` the side-state log to apply (hit) or already applied (miss: None)."""
    from . import sidestate
    d = _level("step")
    key = None if d is None else step_key(links=links, **args)
    if key is None:
        return compute(), None, False
    got = _get(d, "s" + key)
    if got is not None:
        pkg, secs = got
        if _sampled(key):
            with bypass():                      # fresh all the way down: no piece of it from the store
                fresh_pkg = _run_step(compute, msgs, links)
            if digest([pkg["plan"], pkg["msgs"], pkg["errors"], pkg["refused"]]) != \
                    digest([fresh_pkg["plan"], fresh_pkg["msgs"], fresh_pkg["errors"], fresh_pkg["refused"]]):
                _mismatch(d, "step plan", key, pkg["plan"], fresh_pkg["plan"])
            else:
                _note(d, "guard_ok", what="step")
                _note(d, "step_hit", pieces=0, saved=0.0)
            return _as_plan(fresh_pkg, fresh=True), fresh_pkg["side"], False
        if sidestate.apply(pkg["side"]):
            _note(d, "step_hit", pieces=int(pkg.get("pieces", 0)), saved=secs)
            return _as_plan(pkg), pkg["side"], True
    t0 = time.perf_counter()
    p0 = STATE.get("pieces", 0)
    pkg = _run_step(compute, msgs, links)
    pkg["pieces"] = STATE.get("pieces", 0) - p0
    dt = time.perf_counter() - t0
    _note(d, "step_miss", seconds=round(dt, 3))
    if dt >= _min_s() and not pkg["side"].get("inexact"):
        _put(d, "s" + key, pkg, dt)
    return _as_plan(pkg, fresh=True), pkg["side"], False


def _run_step(compute, msgs, links) -> dict:
    """compute() under the side-state recorder; the package of what it made. The plan is the compute's own."""
    from . import sidestate
    n0, e0, r0, t0 = len(msgs), len(links.errors), links.refused, len(links.t3)
    side: dict = {}
    with sidestate.capture(side):
        pl = compute()
    return {"plan": pl, "msgs": list(msgs[n0:]), "errors": list(links.errors[e0:]), "refused": links.refused - r0,
            "t3": list(links.t3[t0:]), "side": side}


# ------------------------------------------------------------------------------------------------ whole setups
SETUP_FIELDS = ("code", "flags", "cell", "robot", "tool", "step", "params", "own_setup", "moves", "reach", "entry",
                "frames", "links")


def setup_fields(i, p, label, moves, reach, F, wk, q, robot, backend, links, work, yaw, table_mode, max_feed_points,
                 tool, kind: str) -> Optional[dict]:
    """The key of a whole setup, field by field (name -> digest), or None when a field is not known (planned, never
    reused). The setups text is left out; the setup's own line and the number of setups are in. The stone is not a
    field: plan_setup compares it where the stored plan read it. The cell enters as the plan sets it before reading
    it (backend_fp cl_scene): work and yaw are key fields (frames)."""
    STATE["cell_parts"] = None
    fp = backend_fp(backend, (work, yaw))
    if fp is None or links.memory is not None:
        return None
    from ..worker.fingerprint import robot_fingerprint, tool_fingerprint
    from .statue_ops import parse_setups
    try:
        su = parse_setups(p.get("setups", ""))
        j = int(p.get("index", 0) or 0)
        own = su[j] if kind == "statue_rough" and 0 <= j < len(su) else None
        f = {"code": code_stamp(), "flags": digest(flags_key()), "cell": fp,
             "robot": digest([robot_fingerprint(robot), np.asarray(robot.tcp_offset, float), int(robot.dof)]),
             "tool": "" if tool is None else tool_fingerprint(tool),
             "step": digest([int(i), label, kind]),
             "params": digest({k: v for k, v in p.items() if k != "setups"}),
             "own_setup": digest([len(su), own]),
             "moves": moves_digest_of(moves), "reach": digest(reach), "entry": digest(np.asarray(q, float)),
             "frames": digest([np.asarray(F, float), np.asarray(wk, float), np.asarray(work, float), float(yaw),
                               table_mode, int(max_feed_points)]),
             "links": digest([links.cfg, links.tiers, links.guard, links.clearance, links.tool_ext_mm, links.on])}
    except Exception:   # noqa: BLE001 - not hashable: not known
        return None
    return f


def setup_key(fields: dict) -> str:
    h = hashlib.sha1(b"setup")
    for k in sorted(fields):
        h.update(k.encode() + b"=" + str(fields[k]).encode() + b";")
    return h.hexdigest()


@contextmanager
def reading():
    """Record what the stone models are read at (stock_guard.READS) inside; yields the record."""
    from . import stock_guard as SG
    prev = SG.READS
    rec = {} if prev is None else prev
    SG.READS = rec
    try:
        yield rec
    finally:
        SG.READS = prev


def _model_meta(m) -> str:
    return digest([str(m.source), np.asarray(m.origin, float), float(m.cell), float(m.band), float(m.h),
                   [int(v) for v in m.shape], int(m.pad), [int(v) for v in m.shape_g]])


def _pack(mask) -> tuple:
    return tuple(int(v) for v in mask.shape), np.packbits(np.asarray(mask, bool).ravel()).tobytes()


def _unpack(t) -> np.ndarray:
    shape, raw = t
    n = int(np.prod(shape))
    return np.unpackbits(np.frombuffer(raw, np.uint8), count=n).astype(bool).reshape(shape)


def _nodes(blocks, shape) -> np.ndarray:
    """Node mask (shape) of the marked blocks (READ_BLOCK nodes a side)."""
    from .stock_guard import READ_BLOCK as b
    ix = [np.minimum(np.arange(int(s)) // b, blocks.shape[k] - 1) for k, s in enumerate(shape)]
    return blocks[np.ix_(*ix)]


def _digest_g(m, gb) -> str:
    """The bound grid values and hot flags in the marked blocks (every node and cell a recorded read can reach)."""
    nm = _nodes(gb, m.g.shape)
    h = hashlib.sha1(np.ascontiguousarray(m.g[nm]).tobytes())
    h.update(np.packbits(m.hot[nm[:-1, :-1, :-1]]).tobytes())
    return h.hexdigest()


def _digest_s(m, sb) -> str:
    """The stone nodes cylinder_gaps reads (stone_all when the part is split off) in the marked blocks."""
    stone = getattr(m, "stone_all", m.stone)
    nm = _nodes(sb, stone.shape)
    return hashlib.sha1(np.packbits(stone[nm]).tobytes()).hexdigest()


def _regions(rec: dict) -> list:
    """The region records of a reading() record: per model its source, grid, whole digest and, when every read was
    placed, the read blocks and the digests of the stone there."""
    from .stock_guard import READ_BLOCK as b
    out = []
    for e in rec.values():
        m = e["model"]
        r = {"source": str(m.source), "meta": _model_meta(m), "full": model_digest(m)}
        if e["other"] or r["full"] is None:
            r["whole"] = True
        else:
            s = np.cumsum(np.cumsum(np.cumsum(e["s"], 0), 1), 2)
            sb = s[tuple(slice(0, -(-int(v) // b)) for v in m.shape)] > 0
            from .stock_guard import read_blocks
            gb = read_blocks(e["g"])
            r.update(g=_pack(gb), s=_pack(sb), dg=_digest_g(m, gb), ds=_digest_s(m, sb),
                     border=sorted(e["border"]))
        out.append(r)
    out.sort(key=lambda r: (r["source"], r["meta"]))
    return out


def regions_ok(regions, models_fn) -> tuple:
    """(True, note) when every stone model the stored plan read reads the same now where it was read (note:
    "outside" when a model differs elsewhere), else (False, why). models_fn() -> the current models (or None)."""
    if regions is None:
        return False, "no region record"
    if not regions:
        return True, ""
    try:
        models = models_fn()
    except Exception as e:   # noqa: BLE001 - not built: not known
        return False, "stone models not built ({})".format(type(e).__name__)
    if models is None:
        return False, "stone models not built"
    by: dict = {}
    for m in models:
        if str(m.source) in by:         # two models of one source: which one a region belongs to is not known
            return False, "stone models share a source"
        by[str(m.source)] = m
    if len({r.get("source") for r in regions}) < len(regions):
        return False, "stone models share a source"           # the stored plan read two models of one source
    outside = False
    for r in regions:
        m = by.get(r["source"])
        if m is None:
            return False, "stone model not found"
        if _model_meta(m) != r["meta"]:
            return False, "stone grid differs"
        full = model_digest(m)
        if full is not None and full == r["full"]:
            continue
        if r.get("whole") or full is None:
            return False, "stone changed (model compared whole)"
        try:
            gb, sb = _unpack(r["g"]), _unpack(r["s"])
            same = _digest_g(m, gb) == r["dg"] and _digest_s(m, sb) == r["ds"] and \
                all(float(v) == float(m.border_lb) for v in r["border"])
        except Exception:   # noqa: BLE001 - a damaged record: not known
            same = False
        if not same:
            return False, "stone changed in the read region"
        outside = True
    return True, "outside" if outside else ""


def _setup_models(a: dict, links):
    """The stone models a roughing or rest step reads (statue_ops.rough_guards with the step's own arguments)."""
    from . import statue_ops as SO
    gb, ga, _why = SO.rough_guards(a["backend"], a["robot"], a["work"], a["F"], a["yaw"], links.station, links.part,
                                   a["tool"], a["p"])
    return [] if gb is None else [gb.model, ga.model]


def _why_tag(why: str) -> str:
    return why.split(":", 1)[-1].strip().split(",")[0].replace(" ", "_")[:24] if why else "none"


def _why_of(d: Path, ident: str, fields: dict, cparts=None) -> str:
    """Why a setup has no entry: the key fields that differ from its last plan, or why it is not known."""
    try:
        old = json.loads((d / "w" / (ident + ".json")).read_text())
    except (OSError, ValueError):
        return "new setup"
    ch = sorted(k for k in SETUP_FIELDS if old.get(k) != fields.get(k))
    if "flags" in ch and isinstance(old.get("_flags"), list):      # name the switches that differ
        a, b = dict(map(tuple, old["_flags"])), dict(json.loads(flags_key()))
        ch[ch.index("flags")] = "flags(" + " ".join(sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))) + ")"
    if "cell" in ch and isinstance(old.get("_cell"), dict) and cparts:   # name the parts of the cell that differ
        oc = old["_cell"]
        ch[ch.index("cell")] = "cell(" + " ".join(sorted(k for k in set(oc) | set(cparts) if oc.get(k) != cparts.get(k))) + ")"
    return "changed: " + ",".join(ch) if ch else "entry not stored"


def _put_fields(d: Path, ident: str, fields: dict, cparts=None) -> None:
    try:
        f = d / "w" / (ident + ".json")
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(".{}.tmp".format(os.getpid()))
        tmp.write_text(json.dumps(dict(fields, _flags=json.loads(flags_key()), _cell=cparts or {}), sort_keys=True))
        os.replace(tmp, f)
    except OSError:
        pass


def _count(hit: bool, why: str, lookup_s: float, plan_s: float, saved_s: float) -> None:
    """The decision counters (lithocam.decisions, bench.json counters.decisions): point setup_reuse, arm "store" (won
    on a hit) then "replan_<why>"; setup_reuse.saved_ms the stored planning seconds a hit did not spend."""
    from .. import decisions as D
    if hit:
        D.record("setup_reuse", [("store", lookup_s)], 0)
        if D.ON:
            D.COUNTS["setup_reuse.saved_ms"] += 1000.0 * float(saved_s)
    else:
        D.record("setup_reuse", [("store", lookup_s), ("replan_" + _why_tag(why), plan_s)], 1)


def plan_setup(args: dict, msgs: list, links, kind: str = "statue_rough"):
    """program._plan_cl of a roughing setup or rest step, reused whole from the store when its key (setup_fields)
    matches and its stone reads the same where the stored plan read it (regions_ok); else planned here while the
    stone reads are recorded, and stored. The reuse-equals-fresh guard plans a share of the hits fresh (bypass) and
    compares; a difference writes DISABLED.json (CLOSURE_REUSE_MISMATCH). Returns (plan, side, hit) as plan_step."""
    from . import program as P
    from . import sidestate
    a = dict(args)
    d = _level("step")
    t0 = time.perf_counter()
    mv, reach = P._rough_reach(a["i"], a["p"], a["moves"], a["F"], a["robot"], a["backend"], links, msgs, a["tool"])

    def compute():
        return P._plan_cl(a["i"], a["p"], a["label"], mv, a["F"], a["wk"], a["q"], a["robot"], a["backend"], links,
                          a["work"], a["yaw"], a["table_mode"], a["max_feed_points"], msgs, tool=a["tool"],
                          reach_pre=(mv, reach))
    fields = None if d is None else setup_fields(a["i"], a["p"], a["label"], mv, reach, a["F"], a["wk"], a["q"],
                                                 a["robot"], a["backend"], links, a["work"], a["yaw"],
                                                 a["table_mode"], a["max_feed_points"], a["tool"], kind)
    cparts = dict(STATE.get("cell_parts") or {})
    if fields is None:
        t1 = time.perf_counter()
        pl = compute()
        if d is not None:
            _note(d, "step_miss", seconds=round(time.perf_counter() - t1, 3), why="no key")
            _count(False, "no key", t1 - t0, time.perf_counter() - t1, 0.0)
        return pl, None, False
    key = setup_key(fields)
    ident = digest([int(a["i"]), a["label"], kind])[:20]
    got = _get(d, "u" + key)
    if got is not None:
        ent, secs = got
        ok, note = regions_ok(ent.get("regions") if isinstance(ent, dict) else None, lambda: _setup_models(a, links))
        if ok and isinstance(ent, dict) and "pkg" in ent:
            pkg = ent["pkg"]
            if _sampled(key):
                with bypass():                  # fresh all the way down: no piece of it from the store
                    fresh = _run_step(compute, msgs, links)
                if digest([pkg["plan"], pkg["msgs"], pkg["errors"], pkg["refused"]]) != \
                        digest([fresh["plan"], fresh["msgs"], fresh["errors"], fresh["refused"]]):
                    _mismatch(d, "setup plan", key, pkg["plan"], fresh["plan"])
                else:
                    _note(d, "guard_ok", what="setup")
                    _note(d, "step_hit", pieces=0, saved=0.0, outside=note == "outside")
                _count(False, "guard", time.perf_counter() - t0, 0.0, 0.0)
                return _as_plan(fresh, fresh=True), fresh["side"], False
            if sidestate.apply(pkg["side"]):
                saved = max(secs - (time.perf_counter() - t0), 0.0)
                _note(d, "step_hit", pieces=int(pkg.get("pieces", 0)), saved=saved, outside=note == "outside")
                _count(True, "", time.perf_counter() - t0, 0.0, saved)
                return _as_plan(pkg), pkg["side"], True
            why = "side state differs"
        else:
            why = note if not ok else "entry unreadable"
    else:
        why = _why_of(d, ident, fields, cparts)
    try:        # the step's stone models built before the record opens (the reach fixed point reads models of its own)
        _setup_models(a, links)
    except Exception:   # noqa: BLE001 - the plan below reports it as it always did
        pass
    t1 = time.perf_counter()
    p0 = STATE.get("pieces", 0)
    with reading() as rec:
        pkg = _run_step(compute, msgs, links)
    pkg["pieces"] = STATE.get("pieces", 0) - p0
    dt = time.perf_counter() - t1
    _note(d, "step_miss", seconds=round(dt, 3), why=why)
    _count(False, why, t1 - t0, dt, 0.0)
    try:
        regions = _regions(rec)
    except Exception:   # noqa: BLE001 - not recorded: not stored
        regions = None
    if regions is not None and dt >= _min_s() and not pkg["side"].get("inexact"):
        _put(d, "u" + key, {"pkg": pkg, "regions": regions}, dt)
    _put_fields(d, ident, fields, cparts)
    return _as_plan(pkg, fresh=True), pkg["side"], False


def _as_plan(pkg: dict, fresh: bool = False):
    """The package's plan with its messages as a worker's plan carries them (a copy: the stored one stays)."""
    pl = pkg["plan"]
    if fresh:
        return pl
    pl = pickle.loads(pickle.dumps(pl, protocol=5))
    pl.msgs, pl.errors, pl.refused, pl.t3 = list(pkg["msgs"]), list(pkg["errors"]), int(pkg["refused"]), \
        list(pkg["t3"])
    return pl
