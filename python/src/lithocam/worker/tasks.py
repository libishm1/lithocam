# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Job handlers of a worker process. The worker keeps one loaded station (part mesh, tools, robot, and the Tesseract
cell when a collision job asked for it) under its key and reuses it until a different key arrives: the work is
recomputed only when the data changed.

Every handler calls the same functions program.expand calls (cam.GENERATORS, program._plan_cl, the cell backend),
with inputs rebuilt from the station JSON and the part triangles; the parent checks fingerprints (station JSON,
tools, robot) and uses a result only where its own state matches bit for bit (studio.parallel)."""
from __future__ import annotations

import time

import numpy as np

from ..studio import cam, ops, program, reuse, sidestate  # noqa: F401  (ops registers its generators in cam.GENERATORS)
from ..studio.progress_events import FrameStages
from . import protocol as P
from .fingerprint import robot_fingerprint, tool_fingerprint

for _m in ("statue_ops", "draw_ops", "stone_ops", "stoneplan_ops"):   # the other generator registries
    try:
        __import__("lithocam.studio." + _m)
    except Exception:   # noqa: BLE001 - an optional pack that does not import: its kinds stay unknown here
        pass


class JobCancelled(Exception):
    pass


class Mismatch(Exception):
    """The worker cannot reproduce the parent's inputs (tool, robot, station, generator kind): the parent plans the
    step itself. Never a result."""


def tool_map(station):
    """The studio's tool map for a station (api.Session._tool_map)."""
    from ..studio.core import lc
    if station.tool_library:
        return {t.id: t for t in lc.read_tool_library(station.tool_library).tools}
    return {t.id: t for t in list(lc.stone_tool_library().tools) + list(lc.wood_tool_library().tools)}


class Ctx:
    """A loaded station."""

    def __init__(self, key: str, obj: dict):
        self.key = key
        text = obj["station_json"]
        self.station = program.Station.from_json(text)
        if self.station.to_json() != text:
            raise Mismatch("the station does not round-trip through JSON")
        tris = np.asarray(obj["tris"], dtype=float)
        self.part = (tris, cam.trimesh(tris))
        self.tools = tool_map(self.station)
        self.bad_tools = {tid for tid, fp in obj.get("tools_fp", {}).items()
                          if tid not in self.tools or tool_fingerprint(self.tools[tid]) != fp}
        self.robot = program.load_robot(obj.get("robot") or self.station.robot)
        self.robot_ok = robot_fingerprint(self.robot) == obj.get("robot_fp")
        self.table_mode = program.check_table(self.station)[0]
        self.framed = {}
        self.backend = None
        self.cell_errors = []           # cellscene.prepare's errors for this cell (fail closed: cell() refuses)
        self.cell_s = 0.0

    def frame(self, tilt: float):
        """(tris, mesh, stock box) of the part seen from a setup tilted by `tilt` (the expansion's in_setup_frame)."""
        if not tilt:
            return self.part[0], self.part[1], self.station.stock
        k = round(float(tilt), 9)
        if k not in self.framed:
            self.framed[k] = program._part_in_frame(self.part, self.station.stock, program._setup_F(tilt))
        return self.framed[k]

    def tool(self, tid: str):
        if tid not in self.tools or tid in self.bad_tools:
            raise Mismatch("tool '{}' differs from the studio's".format(tid))
        return self.tools[tid]

    def cell(self):
        if self.backend is None:
            from ..studio.planner import make_backend
            t = time.perf_counter()
            self.backend = make_backend(self.station, program.CELLS)
            self.cell_s = time.perf_counter() - t
            if self.backend is None:
                raise Mismatch("no collision backend in the worker (tesseract-robotics missing)")
            from .. import cellscene
            # the parent's body clearances, table, floor and fixtures before any job reads the cell (a reuse key
            # or a check made before a step's plan sets the clearances again)
            try:
                self.cell_errors, _ = cellscene.prepare(self.backend, self.station)
            except Exception as e:   # noqa: BLE001 - a refused table kind: the cell stays refused for every job
                self.cell_errors = ["the cell could not be set up for the station: {}".format(e)]
        if self.cell_errors:
            # fail closed (2026-12-06): a cell with set-up errors serves no job (no mask, no plan, no certificate);
            # the job fails and the parent, whose own cell refuses the same way, reports the errors
            from .. import cellscene
            cellscene.refuse(self.cell_errors)
        return self.backend


CTX = {}


def _ctx(key: str) -> Ctx:
    c = CTX.get(key)
    if c is None:
        raise Mismatch("station {} is not loaded in this worker".format(key[:12]))
    return c


def load_station(h, obj, **_):
    key = h["key"]
    t = time.perf_counter()
    c = CTX.get(key)
    if c is None:
        CTX.clear()                                  # one station at a time: memory stays bounded
        c = CTX[key] = Ctx(key, obj)
    if h.get("cell"):
        c.cell()
    from . import sysmem
    import os
    return {"seconds": time.perf_counter() - t, "cell": c.backend is not None, "cell_s": c.cell_s,
            "bad_tools": sorted(c.bad_tools), "robot_ok": c.robot_ok, **sysmem.process_mb(os.getpid())}, None


def _generate(c: Ctx, kind: str, gp: dict, tid: str, tilt: float):
    """(moves, error text or None, side state): the generator call of the expansion. The side state is what the
    call wrote to the module-level report dicts (studio.sidestate); the parent applies it where it takes the moves."""
    if kind not in cam.GENERATORS:
        raise Mismatch("generator '{}' is not known in the worker".format(kind))
    tool = c.tool(tid)
    tris, mesh, stock_f = c.frame(tilt)
    side: dict = {}
    try:
        with sidestate.capture(side):
            moves = cam.GENERATORS[kind](tris, mesh, tool, stock_f, **gp)
        return moves, None, side
    except Exception as e:   # noqa: BLE001 - the expansion reports it as "step N: ... failed: <text>"
        return None, (type(e).__name__, str(e)), side


def generate(h, obj, **_):
    c = _ctx(h["key"])
    t = time.perf_counter()
    moves, err, side = _generate(c, obj["kind"], obj["gp"], obj["tool"], obj["tilt"])
    # scheduling hints for SP3b (no result depends on them): a tool axis that is not vertical makes the step
    # 5-axis (program._plan_cl), and an empty path has nothing to plan
    tilted = bool(moves) and any(program._tilted(m) for m in moves)
    return {"seconds": time.perf_counter() - t, "tilted": tilted, "empty": not moves}, \
        P.pack({"moves": moves, "error": err, "side": side})


def plan_band(h, obj, cancelled=lambda: False, progress=lambda s, t, **k: None, **_):
    """The CAM steps of one band, generated and planned in order from the band's entry joints (q0). Per step:
    {"i", "q_in", "tcp", "moves", "error", "plan"} (plan: program.ClPlan with the worker's messages and errors)."""
    c = _ctx(h["key"])
    if not c.robot_ok:
        raise Mismatch("the robot differs from the studio's")
    robot = c.robot
    backend = c.cell() if obj.get("collisions") else None
    reuse.adopt(obj.get("reuse"))                          # W4: the parent's store, or none
    if backend is not None and obj.get("reuse"):
        reuse.attach(backend, obj["reuse"].get("cell_key"))
    work = c.station.work_frame()
    q = np.asarray(obj["q0"], dtype=float)
    out = []
    t0 = time.perf_counter()
    for s in obj["steps"]:
        if cancelled():
            raise JobCancelled()
        i = s["i"]
        progress(i, "worker: step {} {}".format(i + 1, s["kind"]))
        tool = c.tool(s["tool"])
        robot.tcp_offset = c.station.tool_tcp(tool)
        t = time.perf_counter()
        moves, err, side = _generate(c, s["kind"], s["gp"], s["tool"], s["tilt"])
        t_cam = time.perf_counter() - t
        rec = {"i": i, "q_in": q.copy(), "tcp": np.asarray(robot.tcp_offset, float).copy(), "moves": moves,
               "error": err, "plan": None, "cam_s": t_cam, "side": side}
        if err is None:
            msgs, errors = [], []
            links = program._Links(c.station, robot, backend, c.part, msgs, errors, [], c.table_mode)
            links.report = FrameStages(progress, i)        # stage reports to the parent's progress panel
            lt = s.get("link_tiers")
            links.tiers = lt if lt not in (None, "", []) else None
            links.clearance = None
            F = program._setup_F(s["tilt"])
            wk = program._wk_turn(work, s["yaw"], F)
            _set_cutter(c, backend, s.get("cutter"))       # as the parent's mount() (compared there)
            rec["cutter"] = _cutter_used(backend)
            pside: dict = {}
            hit = False
            if s["kind"] == "statue_rough" and reuse.folder() is not None:
                # W4: the step plan from the store (studio.reuse) when every input is the same (whole-setup key and
                # the stone compared where the stored plan read it, as the parent's run_cl)
                pl, pside, hit = reuse.plan_setup(
                    dict(i=i, p=s["p"], label=s["label"], moves=moves, F=F, wk=wk, q=q, robot=robot,
                         backend=backend, work=work, yaw=s["yaw"], table_mode=c.table_mode,
                         max_feed_points=int(obj["max_feed_points"]), tool=tool), msgs, links, "statue_rough")
            else:
                with sidestate.capture(pside):
                    pl = program._plan_cl(i, s["p"], s["label"], moves, F, wk, q, robot, backend, links, work,
                                          s["yaw"], c.table_mode, int(obj["max_feed_points"]), msgs, tool=tool)
            if not hit:
                pl.msgs, pl.errors, pl.refused = msgs, errors, links.refused
                pl.t3 = list(links.t3)                     # tier 3 counts (measurements) for the parent's stats
            rec["plan"] = pl
            rec["plan_side"] = pside
            q = np.asarray(pl.q_end, dtype=float)
        rec["plan_s"] = time.perf_counter() - t - t_cam
        out.append(rec)
    return {"seconds": time.perf_counter() - t0}, P.pack(out)


def plan_spec(h, obj, cancelled=lambda: False, progress=lambda s, t, **k: None, **_):
    """SP3b: the plan of one 3-axis CAM step from a guessed entry (obj["q"]), on the moves of its generate job (the
    reply bytes, forwarded as they are). Progress events: {"spec": "start"} when planning starts, then
    {"spec": "anchor", "early": ...} with the state the plan depends on (program._plan_cl, spec); the parent checks
    it against its own entry joints and cancels the job on a mismatch. Returns {"plan", "anchor", "side"} or
    {"plan": None, "why"} (a 5-axis step, an empty step, a generator error)."""
    c = _ctx(h["key"])
    if not c.robot_ok:
        raise Mismatch("the robot differs from the studio's")
    reuse.adopt(None)                                      # a speculative 3-axis plan never reads the store
    i = int(obj["i"])
    gen = P.unpack(obj["gen"])
    if gen.get("error") is not None or not gen.get("moves"):
        return {}, P.pack({"plan": None, "why": "no moves"})
    if not sidestate.apply(gen.get("side")):      # the generator's writes, as the parent will have them
        return {}, P.pack({"plan": None, "why": "side state"})
    moves = gen["moves"]
    robot = c.robot
    tool = c.tool(obj["tool"])
    robot.tcp_offset = c.station.tool_tcp(tool)
    backend = c.cell() if obj.get("collisions") else None
    work = c.station.work_frame()
    progress(i, "worker: plan step {} {}".format(i + 1, obj["kind"]), spec="start")
    t = time.perf_counter()
    msgs, errors = [], []
    links = program._Links(c.station, robot, backend, c.part, msgs, errors, [], c.table_mode)
    links.report = FrameStages(progress, i)                # stage reports to the parent's progress panel
    lt = obj.get("link_tiers")
    links.tiers = lt if lt not in (None, "", []) else None
    links.clearance = None
    F = program._setup_F(obj["tilt"])
    wk = program._wk_turn(work, obj["yaw"], F)
    spec = {"tcp": np.asarray(robot.tcp_offset, float).copy()}

    def emit():
        progress(i, "worker: plan step {} anchor".format(i + 1), spec="anchor", early=program._anchor_json(spec))
        if cancelled():
            raise JobCancelled()
    spec["emit"] = emit
    _set_cutter(c, backend, obj.get("cutter"))              # as the parent's mount() (compared there)
    side: dict = {}
    with sidestate.capture(side):
        pl = program._plan_cl(i, obj["p"], obj["label"], moves, F, wk, np.asarray(obj["q"], dtype=float), robot,
                              backend, links, work, float(obj["yaw"]), c.table_mode, int(obj["max_feed_points"]),
                              msgs, spec=spec, tool=tool)
    if not spec.get("usable") or pl.done:
        return {}, P.pack({"plan": None, "why": "5-axis" if spec.get("five") else "nothing to plan"})
    pl.msgs, pl.errors, pl.refused = msgs, errors, links.refused
    pl.t3 = list(links.t3)
    return {"seconds": time.perf_counter() - t}, P.pack({"plan": pl, "anchor": program._anchor_json(spec),
                                                         "side": side, "cutter": _cutter_used(backend),
                                                         "plan_s": time.perf_counter() - t})


def _set_cutter(c: Ctx, be, state) -> None:
    """The cutter bodies of a cutter state (planner.cutter_state_of) in this worker's cell; None removes them."""
    if be is None or not hasattr(be, "set_cutter"):
        return
    if state is None:
        be.set_cutter(None)
    else:
        be.set_cutter(c.tool(state[0]), state[1], list(state[2]), state[3])


def _cutter_used(be):
    f = getattr(be, "cutter_state", None) if be is not None else None
    return f() if f is not None else None


def _scene(c: Ctx, obj: dict):
    """The worker's cell put into the parent's scene state: tool mode, the cutter bodies, and part placement (the
    exact 4x4) or the table angle."""
    be = c.cell()
    if "cutter" in obj:
        _set_cutter(c, be, obj["cutter"])
    if obj.get("tool_mode"):
        be.set_tool_mode(obj["tool_mode"])
    if "clearance" in obj and hasattr(getattr(be, "cell", None), "set_body_clearance"):
        be.cell.set_body_clearance({tuple(k): float(v) for k, v in obj["clearance"]},
                                   {k: float(v) for k, v in obj.get("stock_extra") or []})
    if obj.get("wire_d") and hasattr(getattr(be, "cell", None), "set_wire_diameter"):
        be.cell.set_wire_diameter(float(obj["wire_d"]))
    # positioner fix 11: the worker cell's own axes (planner.ext_axes) decide, and they must match the parent's scene:
    # the table angle, the (E1, E2) pair, or a placed part. A mismatch raises (the parent checks the chunk itself).
    from lithocam.studio.planner import ext_axes
    ne, why = ext_axes(be)
    if why:
        raise ValueError("worker scene refused: " + why)
    has = "e1" if "e1" in obj else ("e12" if "e12" in obj else None)
    if (ne == 1) != (has == "e1") or (ne >= 2) != (has == "e12"):
        raise ValueError("worker scene refused: the worker cell has {} external axes, the parent sent {}".format(
            ne, has or "no axis value"))
    from lithocam import positioner as pz
    if ne == 1:                                 # positioner fix 12: a finite real number, never cast (True, NaN, "0.5")
        e1, why = pz.real_check(obj["e1"], "the parent's table angle", ())
        if why:
            raise ValueError("worker scene refused: " + why)
        be.e1 = float(e1)
    elif ne:
        e12, why = pz.real_check(obj["e12"], "the parent's E1/E2 pair", (ne,))
        if why:
            raise ValueError("worker scene refused: " + why)
        be.e12 = tuple(float(v) for v in e12)
    elif obj.get("placed") is not None and getattr(be, "has_part", False):
        T = np.asarray(obj["placed"], dtype=float)
        last = getattr(be, "_placed", None)
        if last is None or not np.array_equal(last, T):
            from lithocam.robot import _iso
            from tesseract_robotics.tesseract_environment import ChangeJointOriginCommand
            be._placed = T
            be.cell.env.applyCommand(ChangeJointOriginCommand("part_joint", _iso(T)))
            be.cell._mgr = None
            from .. import cellscene
            cellscene.recheck(be)       # a fixture riding on the part: the base checked at this place (fail closed)
    return be


def check_many(h, obj, **_):
    c = _ctx(h["key"])
    be = _scene(c, obj)
    t = time.perf_counter()
    Q = np.asarray(obj["Q"], dtype=float)
    mask = np.asarray(be.in_collision_many(Q, obj.get("E"), certify=bool(obj.get("certify", True))), bool)
    return {"seconds": time.perf_counter() - t}, P.pack(mask)


def check_swept_many(h, obj, **_):
    c = _ctx(h["key"])
    be = _scene(c, obj)
    t = time.perf_counter()
    A, B = np.asarray(obj["A"], dtype=float), np.asarray(obj["B"], dtype=float)
    mask = np.array([bool(be.in_collision_swept(a, b)) for a, b in zip(A, B)], bool)
    return {"seconds": time.perf_counter() - t}, P.pack(mask)


def debug_sleep(h, obj, cancelled=lambda: False, **_):
    """Tests: sleep in small slices (cancel is seen between them); "crash": exit at once with that code."""
    if h.get("crash") is not None:
        import os
        os._exit(int(h["crash"]))
    t_end = time.perf_counter() + float(h.get("seconds", 1.0))
    while time.perf_counter() < t_end:
        if cancelled():
            raise JobCancelled()
        time.sleep(0.02)
    return {"slept": float(h.get("seconds", 1.0))}, P.pack(obj)


def echo(h, obj, **_):
    """Tests: the attachment back, unpickled and pickled again."""
    return {"echo": h.get("text", "")}, (P.pack(obj) if obj is not None else None)


HANDLERS = {"load_station": load_station, "generate": generate, "plan_band": plan_band, "plan_spec": plan_spec,
            "check_many": check_many, "check_swept_many": check_swept_many, "debug_sleep": debug_sleep, "echo": echo}
_STEP_JOBS = ("generate", "plan_band", "plan_spec")       # jobs that run step code: side state reset first


def handle(h: dict, blob, cancelled=lambda: False, progress=lambda s, t, **k: None):
    """(reply header, reply attachment or None) of one request."""
    f = HANDLERS.get(h.get("type"))
    if f is None:
        raise ValueError("unknown request type {!r}".format(h.get("type")))
    import os
    crash = os.environ.get("LITHOCAM_WORKER_TEST_CRASH", "")          # tests: die on these job types
    if crash and h.get("type") in crash.split(","):
        os._exit(3)
    obj = P.unpack(blob) if blob is not None else None
    if h.get("type") in _STEP_JOBS:
        sidestate.reset()                  # each job starts from the import-time report dicts (studio.sidestate)
    try:
        return f(h, obj, cancelled=cancelled, progress=progress)
    except Mismatch as e:
        return {"mismatch": str(e)}, None
