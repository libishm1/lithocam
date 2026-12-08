# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Parallel Generate (SP3): feed lithocam.worker processes from program.expand and take their results in program
order, only where the expansion's own state matches bit for bit. The expansion is then the same as the serial one,
for any worker count. LITHOCAM_WORKERS=1 (or a program with nothing to share out) runs the serial path unchanged.

What runs in workers (docs: outputs/2026-11-16/speed3/DESIGN.md):
- generate: the CAM generator call of every step whose inputs are known from the program alone (kind, parameters,
  tool, setup tilt, stock); rest only with an explicit previous_tool_radius (else it reads earlier steps).
- plan_band: when the program has two or more bands (a band starts at a movej with explicit joints, which sets the
  joints exactly), each band's CAM steps are generated and planned in one worker from those joints.
- check_many / check_swept_many: the 3-axis sample checks and the swept link checks of a step, in chunks, on
  workers whose Tesseract cell is loaded (PooledBackend). Answers are the cell's answers.
- plan_spec (SP3b): a 3-axis step inside a band, planned from a guess of its entry joints as soon as its moves
  exist; the parent takes it only where the plan's anchor (the two places _plan_cl reads the entry joints) holds at
  its own joints, bit for bit (program._spec_anchor_ok). LITHOCAM_SPEC=0 turns it off.
What a worker's generator or planner call writes to the report dicts is carried back and applied where the serial
call writes it (studio.sidestate), or the step is computed here.
Transitions between steps, records, process state, table indexes, the rate check and every step the scan cannot
predict stay in the parent, in order."""
from __future__ import annotations

import json
import math
import pickle
import threading
import time
from collections import Counter
from typing import Dict, List, Optional

import numpy as np

CHUNK_MIN = 1024          # in_collision_many: fewer poses than this are checked here
SWEPT_CHUNK_MIN = 48      # in_collision_swept_many: fewer segments than this are checked here
WAIT_START_S = 2.0        # a collision chunk not started on a worker within this is checked here


class GeneratorError(Exception):
    """A generator exception raised in a worker, with the same text (the expansion reports it as before)."""


class _CamJob:
    __slots__ = ("i", "kind", "gp", "gp_bytes", "tool", "tilt", "yaw", "p", "label", "link_tiers", "band",
                 "future", "q_guess", "cutter")

    def __init__(self, i, kind, gp, tool, tilt, yaw, p, label, link_tiers, q_guess=None, cutter=None):
        self.i, self.kind, self.gp, self.tool, self.tilt, self.yaw = i, kind, gp, tool, tilt, yaw
        self.gp_bytes = pickle.dumps(gp, protocol=5)
        self.p, self.label, self.link_tiers = p, label, link_tiers
        self.band = None
        self.future = None
        self.q_guess = q_guess       # SP3b: the last joints the program sets exactly before this step
        # the cutter bodies the expansion's mount() puts in the cell before this step (planner.cutter_state_of), a
        # guess from the program: the parent takes a worker's plan only when its own cell holds the same state
        self.cutter = cutter


def _cutter_guess(station, tools, tid, p, previous=None):
    """What program._expand's mount(i, tid) passes to set_cutter for a step with parameters p (a guess: the
    parent compares the state it really has). A wire tool runs on the bow saw: mount() leaves the cutter as it
    was (`previous`)."""
    from .planner import cutter_state_of
    from .program import is_wire_tool
    if is_wire_tool(tools[tid]):
        return previous
    ext_mm = float((station.tool_extensions or {}).get(str(tid), 0.0) or 0.0)
    try:
        from ..statue import parse_extension
        segs = parse_extension(p.get("extension", "")) if isinstance(p, dict) else []
    except ValueError:
        segs = []
    return cutter_state_of(tools[tid], ext_mm, segs, float(station.tool_length or 0.0) > 0)


class _Spec:
    """A speculative plan of one 3-axis step (SP3b): its plan_spec job and what the worker sent so far."""
    __slots__ = ("future", "started", "early", "event", "checked", "dropped")

    def __init__(self):
        self.dropped = False         # the parent reached the step first: no job is queued for it any more
        self.future = None
        self.started = False         # the worker began planning (its station and cell were loaded)
        self.early = None            # the anchor (program._anchor_json), sent before the rest of the plan
        self.event = threading.Event()
        self.checked = None          # the parent's verdict on the anchor: True, False, None = not yet


def spec_enabled() -> bool:
    """SP3b switch: LITHOCAM_SPEC=0 plans every step of a band in the parent (the SP3 behaviour)."""
    import os
    return os.environ.get("LITHOCAM_SPEC", "1").strip().lower() not in ("0", "off", "no", "false")


class _Band:
    def __init__(self, q0):
        self.q0 = q0
        self.steps: List[_CamJob] = []
        self.future = None
        self.result = None           # {step index: record} once read


def scan(station, program, tools, part, q0=None) -> tuple:
    """The CAM steps whose generator inputs are known before the expansion, and the bands (lists of them that start
    at a movej with explicit joints). Mirrors the state program._expand keeps (tool, tilt, yaw, joints). Each job
    carries a guess of its entry joints (SP3b): the last joints set exactly before it (`q0`, the expansion's
    start, else each movej with explicit joints); a wrong guess costs time, never a result."""
    from . import catalog, cam
    from .program import _gen_params
    jobs: Dict[int, _CamJob] = {}
    bands: List[_Band] = []
    band: Optional[_Band] = None
    tool = None              # id of the mounted tool, None = none, "?" = not known from the program alone
    tilt = yaw = 0.0
    cutter = None            # the guessed cutter state (_cutter_guess)
    q_known = None if q0 is None else np.asarray(q0, dtype=float)
    for i, st in enumerate(program.steps):
        spec = catalog.BY_ID.get(st.kind)
        if spec is None:
            continue
        p = dict(catalog.default_params(spec), **st.params)
        k = st.kind
        if k in ("movej", "movel") and p.get("target"):
            tg = station.target(str(p["target"]))
            if tg is None:
                continue
            p = dict(p, joints=tg["joints"], pose=tg["pose"])
        if k in ("set_tool", "tool_change"):
            tid = str(p.get("tool", ""))
            if tid in tools:
                tool = tid
                cutter = _cutter_guess(station, tools, tid, p, cutter)
        elif k == "movej":
            if p.get("joints") is not None:
                band = _Band(np.radians(np.asarray(p["joints"], dtype=float)))
                bands.append(band)
                q_known = band.q0
        elif k == "movel":
            band = None
        elif k in ("speed", "pause", "io", "gripper", "comment", "call"):
            pass
        elif k == "setup":                     # math.radians as program._expand: the same bits
            if station.turntable is not None:
                yaw = math.radians(float(p.get("yaw", 0.0)))
            tilt = math.radians(float(p.get("tilt", 0.0)))
        elif k in ("disc_cut", "disc_comb", "disc_ruled"):
            band = None
            tid = str(p.get("tool") or "")
            if tid in tools:
                tool = tid
                cutter = _cutter_guess(station, tools, tid, p, cutter)
        elif k.startswith("print_") or k.startswith("cal_") or k == "wire_ruled":
            band = None
            if k != "wire_ruled":
                cutter = None                  # program._expand removes the cutter bodies for these steps
        elif k == "polish":
            band, tool = None, "?"
        elif k in cam.GENERATORS:
            tid = str(p.get("tool") or "")
            if tid:
                if tid not in tools:
                    continue
                tool = tid
                cutter = _cutter_guess(station, tools, tid, p, cutter)
            if k == "statue_rest_rough":           # generated and planned by the parent (the bodies need its cell)
                band = None
                continue
            if tool in (None, "?") or part is None or station.stock is None:
                continue
            gp = _gen_params(k, p)
            if k == "rest" and not gp.get("previous_tool_radius"):
                band = None                    # reads the earlier steps' cuts or the live stock: the parent's
                continue
            lt = p.get("link_tiers")
            from . import stock_guard as _sg      # the stone present before the step (program._expand does the same)
            ref = _sg.step_ref(station, program, i, k, part)
            if ref is not None:
                p = dict(p, **{_sg.REF_KEY: ref})
            if k == "statue_rough":                # the stone present at its ends (statue_ops, as program._expand)
                from .statue_ops import ROUGH_STONE_KEY
                p = dict(p, **{ROUGH_STONE_KEY: True})
            j = _CamJob(i, k, gp, tool, tilt, yaw, p, spec.label, lt if lt not in (None, "", []) else None, q_known,
                        cutter)
            jobs[i] = j
            if band is not None:
                band.steps.append(j)
                j.band = band
    bands = [b for b in bands if b.steps]
    return jobs, bands


def _station_key(station, robot, tools, part) -> tuple:
    import hashlib
    from ..worker.fingerprint import robot_fingerprint, tool_fingerprint
    from .program import CELLS, referenced_files
    tris = np.ascontiguousarray(part[0], dtype=float)
    tfp = {tid: tool_fingerprint(t) for tid, t in tools.items()}
    rfp = robot_fingerprint(robot)
    text = station.to_json()
    # the bytes of every file the station references (fixture, enclosure and end-effector meshes, ...): a file edited
    # on disk makes the workers load the cell again (until 2026-12-07 they kept the old mesh; a missing file never
    # matches)
    files = json.dumps(referenced_files(station), sort_keys=True)
    h = hashlib.sha1()
    for s in (text, json.dumps(tfp, sort_keys=True), rfp, str(CELLS), station.robot, files):
        h.update(s.encode("utf-8"))
        h.update(b"\0")
    h.update(tris.tobytes())
    key = h.hexdigest()
    blob = pickle.dumps({"station_json": text, "tris": tris, "tools_fp": tfp, "robot": station.robot,
                         "robot_fp": rfp}, protocol=5)
    return key, blob


class PooledBackend:
    """A collision backend whose batch checks are cut into chunks for workers with the same cell loaded; one
    chunk is checked here. Everything else is the wrapped backend's (same object, same state)."""

    def __init__(self, inner, run: "Run"):
        self._inner = inner
        self._run = run

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def _scene(self) -> Optional[dict]:
        be = self._inner
        mode = getattr(be, "_tool_mode", None)
        if mode is None:
            return None
        s = {"tool_mode": mode}
        wd = getattr(getattr(be, "cell", None), "wire_diameter_m", None)
        if wd is not None:
            s["wire_d"] = float(wd)                # the wire body the worker's cell must hold (robot.Cell)
        if hasattr(be, "cutter_state"):
            s["cutter"] = be.cutter_state()        # the cutter bodies the worker's cell must hold
        cell = getattr(be, "cell", None)
        if cell is not None and hasattr(cell, "body_clearance"):   # the body clearances the worker's cell keeps
            s["clearance"] = [[list(k), v] for k, v in sorted(cell.body_clearance.items())]
            s["stock_extra"] = sorted(cell.stock_extra_mm.items())
        # positioner fix 11: the axes of the cell that runs the check (planner.ext_axes), never a cached flag alone
        from .planner import ext_axes
        ne, why = ext_axes(be)
        if why:
            return None                            # no workers: the local check refuses with the reason
        if ne:
            # positioner fix 12: the held values the backend holds (e1, e12), else the cell's own (a TesseractBackend
            # has neither attribute), checked with real_check; anything else: no workers (the local check decides)
            from .. import positioner as pz
            held = getattr(be, "e1" if ne == 1 else "e12", None)
            if held is None:
                held = getattr(getattr(be, "cell", None), "ext_values", None)
            v, why = pz.real_check(held, "the held axis values", () if ne == 1 and np.ndim(held) == 0 else (ne,))
            if why:
                return None
            if ne == 1:
                s["e1"] = float(np.reshape(v, -1)[0])
            else:                                  # a two-axis positioner: the (E1, E2) pair the worker's cell must hold
                s["e12"] = [float(x) for x in v]
        else:
            pl = getattr(be, "_placed", None)
            s["placed"] = None if pl is None else np.asarray(pl, float).tolist()
        return s

    def _split(self, n: int, minimum: int):
        r = self._run
        k = r.pool.cell_ready_idle(r.key) if (r.pool is not None and n >= minimum) else 0
        k = min(k, max(0, n // max(1, minimum // 2) - 1))
        if k <= 0:
            return None
        edges = np.linspace(0, n, k + 2).astype(int)
        return [(int(a), int(b)) for a, b in zip(edges[:-1], edges[1:])]

    def in_collision_many(self, Q, e1=None, certify: bool = True):
        if not hasattr(self._inner, "in_collision_many"):     # positioner fix 13: e.g. a TesseractBackend, row by row
            from .planner import collides_many
            return collides_many(self._inner, Q, e1)
        Q = np.asarray(Q, dtype=float)
        scene = self._scene()
        parts = self._split(len(Q), CHUNK_MIN) if scene is not None else None
        if not parts:
            return self._inner.in_collision_many(Q, e1, certify)
        E = None
        from .planner import ext_axes
        ne, why = ext_axes(self._inner)                 # positioner fix 11: the cell decides
        rows = "_rows1" if ne == 1 else "_rows2"
        if why or (ne and not hasattr(self._inner, rows)):
            return self._inner.in_collision_many(Q, e1, certify)      # unsplit: the backend refuses with its reason
        if ne:      # positioner fix 12: rows checked as the backend does (CellBackend._rows1 / _rows2), never cast
            E, why = getattr(self._inner, rows)(e1, len(Q))
            if why:
                return self._inner.in_collision_many(Q, e1, certify)
            if ne == 1:
                E = np.asarray(E, float).reshape(len(Q))
        futs = []
        for a, b in parts[1:]:
            obj = dict(scene, Q=Q[a:b], E=None if E is None else E[a:b], certify=certify)
            futs.append(self._run._submit_chunk("check_many", obj))
        a0, b0 = parts[0]
        local = np.asarray(self._inner.in_collision_many(Q[a0:b0], None if E is None else E[a0:b0], certify), bool)
        out = [local]
        for (a, b), f in zip(parts[1:], futs):
            m = self._run._chunk_result(f)
            if m is None:
                m = np.asarray(self._inner.in_collision_many(Q[a:b], None if E is None else E[a:b], certify), bool)
            out.append(np.asarray(m, bool))
        self._run.stats["chunks_many"] += len(parts) - 1
        return np.concatenate(out)

    def in_collision_swept_many(self, A, B):
        A, B = np.asarray(A, dtype=float), np.asarray(B, dtype=float)
        scene = self._scene()
        parts = self._split(len(A), SWEPT_CHUNK_MIN) if scene is not None else None
        def local(a, b):
            many = getattr(self._inner, "in_collision_swept_many", None)     # the GPU swept clear (LITHOCAM_GPU_SWEPT=1)
            if many is not None and b > a:
                return np.asarray(many(A[a:b], B[a:b]), bool)
            return np.array([bool(self._inner.in_collision_swept(x, y)) for x, y in zip(A[a:b], B[a:b])], bool)
        if not parts:
            return local(0, len(A))
        futs = [self._run._submit_chunk("check_swept_many", dict(scene, A=A[a:b], B=B[a:b])) for a, b in parts[1:]]
        out = [local(*parts[0])]
        for (a, b), f in zip(parts[1:], futs):
            m = self._run._chunk_result(f)
            out.append(local(a, b) if m is None else np.asarray(m, bool))
        self._run.stats["chunks_swept"] += len(parts) - 1
        return np.concatenate(out)


class Run:
    """One expansion's share of the pool."""

    def __init__(self, pool, key, jobs, bands, use_bands, backend, cancel, robot_name):
        self.pool, self.key, self.jobs, self.bands, self.use_bands = pool, key, jobs, bands, use_bands
        self.cancel = cancel
        self.tag = ("expand", id(self), time.time())
        self.stats = Counter()
        self.waits = 0.0
        self.t0 = time.perf_counter()
        self._band_rec: Dict[int, dict] = {}
        self._used_moves: Dict[int, object] = {}
        self.backend = PooledBackend(backend, self) if backend is not None and \
            getattr(backend, "checks_collision", False) and hasattr(backend, "in_collision_many") else backend
        self.robot_name = robot_name
        self.spec: Dict[int, _Spec] = {}     # SP3b: speculative plans by step
        self.spec_args = None                # (collisions, max_feed_points) when SP3b is on for this run
        self.closed = False
        self._lock = threading.Lock()
        self.trace: List[tuple] = []         # (seconds since start, step, event): when spec jobs moved
        self.report = None                   # stage sink of the expansion (progress_events.Reporter.stage) or None

    def _stage_frame(self, hh) -> bool:
        """A worker's stage report (a progress frame with "stage") given to the expansion's progress sink. True
        when the frame was one: it is display only and leaves the trace and the job's state alone."""
        from .progress_events import frame_to_stage
        try:
            return frame_to_stage(self.report, hh) if hh.get("stage") else False
        except Exception:   # noqa: BLE001 - a progress sink never breaks the run
            return True

    # ------------------------------------------------------------------ waiting
    def _wait(self, fut):
        from .program import _check_cancel
        t = time.perf_counter()
        try:
            while True:
                _check_cancel(self.cancel)
                try:
                    return fut.result(timeout=0.1)
                except TimeoutError:
                    continue
                except Exception as e:   # noqa: BLE001 - concurrent.futures.TimeoutError is TimeoutError (3.11+)
                    if type(e).__name__ == "TimeoutError":
                        continue
                    raise
        finally:
            self.waits += time.perf_counter() - t

    def _submit_chunk(self, kind, obj):
        return self.pool.submit(kind, {}, pickle.dumps(obj, protocol=5), key=self.key, cell=True,
                                tag=self.tag + ("chunk",), prio=-1.0, needs_cell_ready=True)

    def _chunk_result(self, fut):
        """A chunk's mask, or None (checked here instead) when it could not run on a worker."""
        from ..worker.pool import JobCancelled
        t_end = time.perf_counter() + WAIT_START_S
        while not fut.done() and time.perf_counter() < t_end:
            time.sleep(0.002)
        if not fut.done():
            # still queued (no cell-ready worker came free): take it back; a running one is waited for
            self.pool.cancel(self.tag + ("chunk",), kill=False)
        try:
            h, blob = self._wait(fut)
        except JobCancelled:
            self.stats["chunks_local"] += 1
            return None
        except Exception:   # noqa: BLE001 - a crashed or failed chunk is checked here: same answers
            self.stats["chunks_failed"] += 1
            return None
        if h.get("mismatch") or blob is None:
            self.stats["chunks_mismatch"] += 1
            return None
        return pickle.loads(blob)

    # ------------------------------------------------------------------ what expand asks
    def moves(self, i, kind, gp, tool, tilt):
        """The worker's moves of step i, or None (generate here): only when the step's inputs are the scan's."""
        j = self.jobs.get(i)
        if j is None or j.kind != kind or getattr(tool, "id", None) != j.tool or float(tilt) != j.tilt or \
                pickle.dumps(gp, protocol=5) != j.gp_bytes:
            self.stats["moves_local"] += 1
            return None
        if j.band is not None and self.use_bands:
            rec = self._band_record(j)
            if rec is None:
                self.stats["moves_local"] += 1
                return None
            moves, err, side = rec["moves"], rec["error"], rec.get("side")
        else:
            s = self.spec.get(i)
            if s is not None and j.future is not None and not j.future.done():
                with self._lock:
                    s.dropped = True          # the parent waits for these moves: it plans the step sooner itself
            res = self._result(j.future)
            if res is None:
                self.stats["moves_local"] += 1
                return None
            moves, err, side = res.get("moves"), res.get("error"), res.get("side")
        # what the generator call wrote besides its moves (report dicts), applied here, where the serial call
        # writes it; when it cannot be carried exactly the step is generated here (studio.sidestate)
        from . import sidestate
        if not sidestate.apply(side):
            self.stats["side_local"] += 1
            self.stats["moves_local"] += 1
            return None
        if err is not None:
            self.stats["moves_worker_error"] += 1
            raise GeneratorError(err[1])
        self.stats["moves_worker"] += 1
        self._used_moves[i] = moves
        return moves

    def plan(self, i, moves, q, tcp, yaw, tilt, what, robot=None, links=None):
        """The worker's plan of step i (program.ClPlan), or None (plan here): the band's record when the moves are
        the worker's and the entry joints, TCP, table angle and tilt equal the worker's bit for bit; else a
        speculative plan (SP3b) whose anchor holds at q (_spec_plan)."""
        from . import sidestate
        rec = self._band_rec.get(i)
        if rec is None:
            return self._spec_plan(i, moves, q, tcp, yaw, tilt, what, robot, links)
        if what or rec.get("plan") is None:
            return None
        j = self.jobs[i]
        if self._used_moves.get(i) is not moves or rec["moves"] is not moves:
            self.stats["plan_local_moves"] += 1
            return None
        if np.asarray(q, dtype=float).tobytes() != np.asarray(rec["q_in"], dtype=float).tobytes() or \
                np.asarray(tcp, dtype=float).tobytes() != np.asarray(rec["tcp"], dtype=float).tobytes() or \
                float(yaw) != j.yaw or float(tilt) != j.tilt:
            self.stats["plan_local_state"] += 1
            return None
        if rec.get("cutter") != self._cutter_now():
            self.stats["plan_local_cutter"] += 1
            return None
        if not sidestate.apply(rec.get("plan_side")):
            self.stats["plan_local_side"] += 1
            return None
        self.stats["plan_worker"] += 1
        return rec["plan"]

    def _cutter_now(self):
        """The cutter state of the parent's cell now (None without a cell that holds a cutter)."""
        f = getattr(self.backend, "cutter_state", None) if self.backend is not None else None
        return f() if f is not None else None

    # ------------------------------------------------------------------ SP3b: speculative 3-axis plans
    def _on_generated(self, j: "_CamJob", fut) -> None:
        """Done callback of a step's generate job (a pool reader thread): queue its speculative plan from the
        step's guessed entry joints, on the generate reply as it came (no second pickling of the moves)."""
        s = self.spec.get(j.i)
        if s is None or self.closed or fut.cancelled() or fut.exception() is not None or self.spec_args is None:
            return
        h, blob = fut.result()
        if h.get("mismatch") or blob is None or j.q_guess is None or h.get("tilted") or h.get("empty"):
            return                                    # a 5-axis step (the ladder reads q itself) or nothing to plan
        coll, mfp = self.spec_args

        def on_event(hh, s=s, i=j.i):
            if self._stage_frame(hh):
                return
            self._mark(i, hh.get("spec") or "progress")
            if hh.get("spec") == "start":
                s.started = True
            elif hh.get("spec") == "anchor":
                s.early = hh.get("early")
            s.event.set()
        obj = {"i": j.i, "kind": j.kind, "tool": j.tool, "tilt": j.tilt, "yaw": j.yaw, "p": j.p, "label": j.label,
               "link_tiers": j.link_tiers, "q": np.asarray(j.q_guess, float), "collisions": bool(coll),
               "cutter": j.cutter,
               "max_feed_points": int(mfp), "gen": blob}
        with self._lock:
            if self.closed or s.dropped:              # the parent is at this step already: it plans it sooner
                return
            try:
                s.future = self.pool.submit("plan_spec", {}, pickle.dumps(obj, protocol=5), key=self.key,
                                            cell=bool(coll), tag=self.tag + ("spec",), prio=j.i + 0.5,
                                            on_event=on_event)
                # priority: program order, after this step's own generate job and before later steps' (a later
                # step's CAM is needed later than this plan)
            except RuntimeError:                      # the pool was shut down
                return
            s.future.add_done_callback(lambda f, s=s: s.event.set())
            self.stats["spec_submitted"] += 1
            self._mark(j.i, "spec queued")

    def _spec_plan(self, i, moves, q, tcp, yaw, tilt, what, robot, links):
        """A speculative plan of step i when it is proven equal to planning here from q (else None, plan here).
        Timing policy (the result is the same either way): a job still queued, or loading its station, is dropped
        and the step planned here; a job planning is waited for until its anchor arrives; a wrong anchor cancels
        it."""
        from . import sidestate
        from .program import _anchor_back, _check_cancel, _spec_anchor_ok
        s = self.spec.get(i)
        if s is None or what or robot is None or links is None:
            return None
        with self._lock:
            if s.future is None:                      # no job queued yet (its moves just came): plan here
                s.dropped = True
                self.stats["spec_not_queued"] += 1
                self._mark(i, "not_queued")
                return None
        j = self.jobs[i]
        if self._used_moves.get(i) is not moves or links.guard is not None or links.clearance is not None or \
                links.tiers != j.link_tiers or float(yaw) != j.yaw or float(tilt) != j.tilt:
            self.stats["spec_local_state"] += 1
            self._mark(i, "local_state")
            self._spec_drop(s)
            return None
        t = time.perf_counter()
        self._mark(i, "parent at step")
        try:
            while not s.future.done() and s.early is None:
                _check_cancel(self.cancel)
                if not s.started:                     # queued or still loading: planning here is sooner
                    self.stats["spec_not_started"] += 1
                    self._mark(i, "not_started")
                    self._spec_drop(s)
                    return None
                s.event.wait(0.05)
                s.event.clear()
            early = s.early
            if early is None and s.future.done():
                res = self._spec_result(s)
                early = None if res is None else res.get("anchor")
            if early is None:
                self.stats["spec_no_plan"] += 1
                self._mark(i, "no_plan")
                return None
            a = _anchor_back(early)
            ok = np.asarray(tcp, dtype=float).tobytes() == np.asarray(a["tcp"], dtype=float).tobytes() and \
                _spec_anchor_ok(robot, q, a)
            if not ok:
                self.stats["spec_mismatch"] += 1
                self._mark(i, "mismatch")
                self._spec_drop(s)
                return None
            while not s.future.done():
                _check_cancel(self.cancel)
                s.event.wait(0.05)
                s.event.clear()
            res = self._spec_result(s)
            if res is None or res.get("plan") is None:
                self.stats["spec_no_plan"] += 1
                self._mark(i, "no_plan")
                return None
            if res.get("anchor") != early:            # the reply's anchor is the one checked
                self.stats["spec_mismatch"] += 1
                self._mark(i, "mismatch")
                return None
            if res.get("cutter") != self._cutter_now():
                self.stats["spec_local_cutter"] += 1
                self._mark(i, "cutter")
                return None
            if not sidestate.apply(res.get("side")):
                self.stats["spec_local_side"] += 1
                return None
            self.stats["spec_used"] += 1
            self._mark(i, "used")
            self.stats["spec_plan_s"] += float(res.get("plan_s", 0.0))
            return res["plan"]
        finally:
            self.waits += time.perf_counter() - t

    def _mark(self, i, what) -> None:
        self.trace.append((round(time.perf_counter() - self.t0, 2), i, what))

    def _spec_result(self, s: _Spec) -> Optional[dict]:
        try:
            h, blob = s.future.result(timeout=0)
        except Exception:   # noqa: BLE001 - failed, crashed or cancelled: plan here
            self.stats["spec_failed"] += 1
            return None
        if h.get("mismatch") or blob is None:
            self.stats["spec_failed"] += 1
            return None
        return pickle.loads(blob)

    def _spec_drop(self, s: _Spec) -> None:
        if s.future is not None and not s.future.done():
            self.pool.cancel_job(s.future)

    def _result(self, fut) -> Optional[dict]:
        from ..worker.pool import WorkerCrashed
        if fut is None:
            return None
        try:
            h, blob = self._wait(fut)
        except WorkerCrashed:
            raise
        except Exception:   # noqa: BLE001 - a worker that failed (not crashed): this step is computed here
            self.stats["worker_failed"] += 1
            return None
        if h.get("mismatch") or blob is None:
            self.stats["mismatch"] += 1
            self.stats["mismatch: " + str(h.get("mismatch"))[:60]] += 1
            return None
        return pickle.loads(blob)

    def _band_record(self, j: _CamJob) -> Optional[dict]:
        b = j.band
        if b.result is None:
            from ..worker.pool import WorkerCrashed
            try:
                h, blob = self._wait(b.future)
            except WorkerCrashed:
                raise
            except Exception:   # noqa: BLE001
                self.stats["worker_failed"] += 1
                b.result = {}
                return None
            if h.get("mismatch") or blob is None:
                self.stats["mismatch"] += 1
                self.stats["mismatch: " + str(h.get("mismatch"))[:60]] += 1
                b.result = {}
                return None
            b.result = {r["i"]: r for r in pickle.loads(blob)}
            for i, r in b.result.items():
                self._band_rec[i] = r
                self.stats["band_cam_s"] += r.get("cam_s", 0.0)
                self.stats["band_plan_s"] += r.get("plan_s", 0.0)
        return b.result.get(j.i)

    def info(self) -> dict:
        from ..worker.pool import default_rule
        out = {"workers": self.pool.size, "threads_per_worker": self.pool.threads, "jobs": len(self.jobs),
               "default_rule": default_rule(),
               "bands": len(self.bands), "bands_in_workers": bool(self.use_bands),
               "wait_s": round(self.waits, 3), "stats": dict(self.stats), "pool": dict(self.pool.stats),
               "trace": list(self.trace)}
        return out

    def close(self, abort: bool = False) -> None:
        """End of the expansion: drop this run's queued jobs; on abort (cancel, an error) also kill its running
        ones. Station and cell loads stay in the workers for the next Generate."""
        with self._lock:
            self.closed = True
        self.pool.cancel(self.tag, kill=abort)
        self.pool.cancel(self.tag + ("chunk",), kill=abort)
        self.pool.cancel(self.tag + ("spec",), kill=False)        # queued ones dropped
        for s in list(self.spec.values()):
            if s.future is not None and not s.future.done():
                if abort:
                    self.pool.cancel(self.tag + ("spec",), kill=True)
                    break
                self.pool.cancel_job(s.future)             # running ones stop at their next check


def start(station, robot, program, tools, part, backend, leftover, q0, max_feed_points, cancel) -> Optional[Run]:
    """A Run for this expansion, or None for the serial path: LITHOCAM_WORKERS=1, no part, nothing to share."""
    from ..worker.pool import get_pool, workers_setting
    from .planner import CellBackend, DeferredBackend
    n = workers_setting()
    if n <= 1 or part is None:
        return None
    from .program import HOME
    q_start = np.asarray(q0 if q0 is not None else HOME.get(station.robot, [0.0] * robot.dof), dtype=float)
    jobs, bands = scan(station, program, tools, part, q_start)
    deferred = isinstance(backend, DeferredBackend)   # SP3c: built below, after the jobs are submitted
    coll = backend is not None and getattr(backend, "checks_collision", False)
    cell_kind = coll and (backend.kind is CellBackend if deferred else type(backend) is CellBackend)
    if not jobs and not cell_kind:
        return None
    pool = get_pool(n)
    if pool.incompatible or (not pool.workers() and pool.capacity(bool(cell_kind)) < 1):
        return None                                       # no usable worker: the serial path
    key, blob = _station_key(station, robot, tools, part)
    pool.register_station(key, blob)
    use_bands = len(bands) >= 2 and (backend is None or cell_kind)
    run = Run(pool, key, jobs, bands, use_bands, None if deferred else backend, cancel, station.robot)
    if not cell_kind and run.backend is not backend:
        run.backend = backend                             # a backend whose cell a worker cannot rebuild: no chunks
    if spec_enabled() and (backend is None or cell_kind):
        run.spec_args = (bool(coll), int(max_feed_points))   # SP3b: 3-axis steps planned from a guess as well
    for i in sorted(jobs):
        j = jobs[i]
        if j.band is not None and use_bands:
            continue
        j.future = pool.submit("generate", {}, pickle.dumps(
            {"kind": j.kind, "gp": j.gp, "tool": j.tool, "tilt": j.tilt}, protocol=5),
            key=key, tag=run.tag, prio=float(i))
        j.future.add_done_callback(lambda f, i=i: run._mark(i, "moves ready"))
        if run.spec_args is not None:
            run.spec[i] = _Spec()                             # registered before the moves can arrive
            j.future.add_done_callback(lambda f, j=j: run._on_generated(j, f))
    from . import reuse as _reuse                         # W4: the workers plan from the same store
    if _reuse.folder() is not None:
        _reuse.STATE["cell_key"] = _reuse.cell_key(station, robot, tools, part)
    rcfg = _reuse.config()
    if use_bands:
        for b in bands:
            steps = [{"i": j.i, "kind": j.kind, "gp": j.gp, "tool": j.tool, "tilt": j.tilt, "yaw": j.yaw,
                      "p": j.p, "label": j.label, "link_tiers": j.link_tiers, "cutter": j.cutter} for j in b.steps]
            b.future = pool.submit("plan_band", {}, pickle.dumps(
                {"steps": steps, "q0": b.q0, "collisions": bool(coll), "max_feed_points": int(max_feed_points),
                 "reuse": rcfg},
                protocol=5), key=key, cell=bool(coll), tag=run.tag, prio=float(b.steps[0].i),
                on_event=run._stage_frame)
    if deferred:
        # the jobs are out: the workers generate while the cell is built here (SP3c)
        try:
            built = backend.get()
        except BaseException:
            run.close(abort=True)
            raise
        run.stats["cell_deferred"] += 1
        run.backend = PooledBackend(built, run) if built is not None and getattr(built, "checks_collision", False) \
            and hasattr(built, "in_collision_many") else built
        if built is None or type(built) is not CellBackend:
            cell_kind = False
        backend = built
    if cell_kind and run.backend is not backend:
        pool.warm(key, cell=True, count=pool.size)        # idle workers load the cell for the collision chunks
    return run


__all__ = ["start", "scan", "Run", "PooledBackend", "GeneratorError"]
