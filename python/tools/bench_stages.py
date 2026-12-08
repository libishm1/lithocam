# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Stage harness for the GPU plan (GPU_PLAN.md, stages S0 and S2): capture the inputs and CPU outputs of the hot
collision calls of a planning run, replay them on the CPU (and on a GPU function when one exists for the case),
write the STAGES.md table, rank the stages of a bench.json, and study how many Tesseract calls a perfect check
order could save in the lazy ladder.

    python tools/bench_stages.py capture --out DIR [--max 2000] [--no-study] -- CMD ...
    python tools/bench_stages.py fixture --out DIR            small ur10e fixture, in process (tests, small numbers)
    python tools/bench_stages.py replay DIR [--repeat 3] [--max-samples 300] [--out-dir OUT]
    python tools/bench_stages.py ladder DIR [--threshold 0.2] [--out-dir OUT]       S2: the oracle bound
    python tools/bench_stages.py table DIR                                          STAGES.md from replay.json
    python tools/bench_stages.py --profile BENCH.json [--oracle ladder_study.json] [--workers N]

Capture. The command runs as a child with LITHOCAM_CAPTURE_DIR set, LITHOCAM_WORKERS=1 and the stage_poll folder first
on PYTHONPATH: its sitecustomize loads this file in every lithocam process and calls patch_robot and patch_planner
on lithocam.robot and lithocam.studio.planner. Nothing else changes: the wrapped calls return what they returned.
Per process it keeps, per scene (one collision cell), a journal that rebuilds the scene (the CellBackend constructor
arguments, or the Cell constructor, then the calls that changed the scene, with the part meshes copied by content
hash) and bounded reservoir samples (LITHOCAM_CAPTURE_MAX per call kind and scene) of the inputs and the CPU
verdict of the discrete contact test (Cell.in_collision and in_collision_many rows) and the swept test. Files:
scenes.json, s<scene>_<kind>.npz, files/, ladder_<pid>.jsonl, written every 30 s and at exit.

Replay. The scene is rebuilt from the journal and every sample is called again on the CPU: its verdict must equal the
captured one (bit exact: a bool), or the case is reported "capture invalid" and no speed number counts. The CPU time
is the median and IQR over the samples (each the median of the repeats, with the pose cache cleared). A GPU column is
filled only for a case that has a function in GPU_FUNCS: fn(ctx, arrays) -> (verdict codes, seconds), codes 0 clear,
1 contact, 2 borderline (the CPU decides). The GPU only orders and pre-sorts, Bullet decides every verdict: the 2x2
table is GPU clear / GPU not clear against CPU clear / CPU contact, a GPU clear on a CPU contact is a false clear,
and the gate fails on any (the exit code is 1).

S2, the ladder oracle study. The lazy ladder (studio/planner.py ladder) takes the least-cost path through the IK
nodes, Bullet-checks the nodes of that path it has not checked, removes the colliding ones and repeats. The recorder
keeps, per ladder call, each round's path and every check (node, verdict, the number of cell.contact calls it
cost: 0 for a pose-cache hit, else 1). A perfect oracle that knew every verdict would put the final clear path first
and Bullet would check only that path's nodes (it must: Bullet decides every verdict). So the calls a perfect order
saves are all the calls on nodes that collide or that sit on an abandoned path. The bound is that saving as a
share of the ladder's cell.contact calls; the gate is >= 20 % (S4 worth doing). It is an upper bound: a real
pre-sort is not perfect.
"""
from __future__ import annotations

import argparse
import atexit
import hashlib
import inspect
import json
import math
import os
import random
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Dict, List, Optional

import numpy as np

HERE = Path(__file__).resolve().parent
CLEAR, CONTACT, BORDER = 0, 1, 2
GPU_FUNCS: Dict[str, Callable] = {}      # case ("contact", "swept") -> fn(ctx, arrays) -> (codes (n,), seconds)
TOOL_FIELDS = ("id", "kind", "diameter", "flute_length", "shank_diameter", "stickout", "holder_diameter",
               "holder_length", "neck_diameter")


# ------------------------------------------------------------------------------------------------ capture state
class _Res:
    """A bounded reservoir sample: offer() says which slot a new item takes (or None), put() stores it."""

    def __init__(self, cap, rng):
        self.cap, self.rng, self.items, self.seen = int(cap), rng, [], 0

    def offer(self) -> Optional[int]:
        self.seen += 1
        if len(self.items) < self.cap:
            self.items.append(None)
            return len(self.items) - 1
        j = self.rng.randrange(self.seen)
        return j if j < self.cap else None

    def put(self, slot, item):
        self.items[slot] = item


class _Scene:
    def __init__(self, sid, cap, rng):
        self.sid, self.kind, self.ctor, self.journal, self.notes = sid, "cell", {}, [], []
        self.ok = True
        self.res = {"contact": _Res(cap, rng), "swept": _Res(cap, rng)}
        self.n_ext = 0


class _Lad:
    """One ladder call being recorded."""

    def __init__(self, label, scene):
        self.label, self.scene, self.t0 = label, scene, time.perf_counter()
        self.rounds, self.last, self.missing = [], None, 0

    def new_round(self, path, missing):
        self.rounds.append({"path": path, "q": []})
        self.missing = missing


class _Cap:
    def __init__(self, d, cap_max=2000, study=True, period=30.0):
        self.dir = Path(d)
        (self.dir / "files").mkdir(parents=True, exist_ok=True)
        self.cap, self.study, self.period = int(cap_max), bool(study), float(period)
        self.rng = random.Random(20261203)
        self.scenes: Dict[str, _Scene] = {}
        self.by_cell: Dict[int, str] = {}
        self.depth = 0                 # inside a journaled call or a constructor: nested calls are not journaled
        self.hot = 0                   # inside a sampled hot call
        self.contacts = 0              # Cell._contact calls so far in this process
        self.lad: Optional[_Lad] = None
        self.files: Dict[str, str] = {}
        self.last_flush = time.perf_counter()
        self.pid = os.getpid()
        self.nsc = 0
        self.lad_file = None
        atexit.register(self.flush)

    # -- scenes
    def new_scene(self, cell) -> _Scene:
        self.nsc += 1
        sid = "{}_{}".format(self.pid, self.nsc)
        sc = _Scene(sid, self.cap, self.rng)
        self.scenes[sid] = sc
        self.by_cell[id(cell)] = sid
        return sc

    def scene(self, cell) -> Optional[_Scene]:
        sid = self.by_cell.get(id(cell))
        return None if sid is None else self.scenes.get(sid)

    # -- serialization of journal arguments
    def copy_file(self, path) -> str:
        h = hashlib.sha1()
        with open(path, "rb") as f:
            for blk in iter(lambda: f.read(1 << 20), b""):
                h.update(blk)
        name = h.hexdigest()[:16] + Path(path).suffix
        dst = self.dir / "files" / name
        if not dst.exists():
            shutil.copyfile(path, dst)
        return name

    def ser(self, v, sc: Optional[_Scene] = None):
        if isinstance(v, np.ndarray):
            return {"__nd__": v.tolist(), "dtype": str(v.dtype)}
        if isinstance(v, np.generic):
            return v.item()
        if v is None or isinstance(v, (bool, int, float)):
            return v
        if isinstance(v, (str, os.PathLike)):
            s = os.fspath(v)
            try:
                if os.path.isfile(s):
                    return {"__file__": self.copy_file(s)}
            except OSError:
                pass
            return s
        if isinstance(v, tuple):
            return {"__tuple__": [self.ser(x, sc) for x in v]}
        if isinstance(v, list):
            return [self.ser(x, sc) for x in v]
        if isinstance(v, dict):
            return {"__dict__": [[self.ser(k, sc), self.ser(x, sc)] for k, x in v.items()]}
        try:
            from lithocam.studio import spindles
            for k, s in spindles.PRESETS.items():
                if s is v:
                    return {"__spindle__": k}
        except Exception:  # noqa: BLE001
            pass
        if any(hasattr(v, f) for f in ("flute_length", "stickout", "shank_diameter")):
            return {"__obj__": {f: self.ser(getattr(v, f), sc) for f in TOOL_FIELDS if hasattr(v, f)}}
        if sc is not None:
            sc.ok = False
            sc.notes.append("cannot record an argument of type " + type(v).__name__)
        return {"__unrecorded__": type(v).__name__}

    def journal(self, sc: Optional[_Scene], target: str, name: str, args, kwargs):
        if sc is None:
            return
        sc.journal.append({"t": target, "m": name, "a": [self.ser(a, sc) for a in args],
                           "k": {k: self.ser(v, sc) for k, v in kwargs.items()}})

    # -- output
    def flush(self):
        try:
            meta = {}
            for sid, sc in self.scenes.items():
                meta[sid] = {"kind": sc.kind, "ctor": sc.ctor, "journal": sc.journal, "ok": sc.ok, "notes": sc.notes,
                             "n_ext": sc.n_ext, "seen": {k: r.seen for k, r in sc.res.items()}}
                for kind, r in sc.res.items():
                    items = [x for x in r.items if x is not None]
                    if not items:
                        continue
                    self._write_npz(self.dir / "s{}_{}.npz".format(sid, kind), kind, items, sc.n_ext)
            tmp = self.dir / "scenes_{}.json.tmp".format(self.pid)
            tmp.write_text(json.dumps(meta))
            os.replace(tmp, self.dir / "scenes_{}.json".format(self.pid))
        except OSError:
            pass
        self.last_flush = time.perf_counter()

    @staticmethod
    def _write_npz(path, kind, items, n_ext):
        def ext(i, key):
            e = [x[key] for x in items]
            has = np.array([x is not None for x in e], bool)
            E = np.zeros((len(e), n_ext))
            for k, x in enumerate(e):
                if x is not None and n_ext:
                    E[k] = np.asarray(x, float).reshape(n_ext)
            return E, has
        if kind == "contact":
            E, has = ext(0, 1)
            arr = dict(Q=np.array([x[0] for x in items], float), E=E, hasE=has,
                       margin=np.array([x[2] for x in items], float), v=np.array([x[3] for x in items], np.uint8))
        else:
            Ea, ha = ext(0, 3)
            Eb, hb = ext(0, 4)
            arr = dict(qa=np.array([x[0] for x in items], float), qb=np.array([x[1] for x in items], float),
                       Ea=Ea, hasEa=ha, Eb=Eb, hasEb=hb, margin=np.array([x[2] for x in items], float),
                       self_step=np.array([x[5] for x in items], float), v=np.array([x[6] for x in items], np.uint8))
        tmp = str(path) + ".tmp.npz"
        np.savez(tmp, **arr)
        os.replace(tmp, path)

    def tick(self):
        if time.perf_counter() - self.last_flush >= self.period:
            self.flush()

    def write_ladder(self, rec):
        if self.lad_file is None:
            self.lad_file = open(self.dir / "ladder_{}.jsonl".format(self.pid), "a", encoding="utf-8")
        self.lad_file.write(json.dumps(rec, separators=(",", ":")) + "\n")
        self.lad_file.flush()


_CAP: Optional[_Cap] = None


def install_capture(d, cap_max=None, study=True, period=30.0):
    """Start capturing into directory d in this process and patch the modules already imported (the sitecustomize
    route patches each module as it loads). Returns the capture object."""
    global _CAP
    _CAP = _Cap(d, cap_max or int(os.environ.get("LITHOCAM_CAPTURE_MAX", "2000") or 2000), study, period)
    for name, fn in (("lithocam.robot", "patch_robot"), ("lithocam.studio.planner", "patch_planner")):
        m = sys.modules.get(name)
        if m is None:
            __import__(name)
            m = sys.modules[name]
        globals()[fn](m)
    return _CAP


def uninstall_capture():
    """Take the wrappers off (tests): the originals come back."""
    global _CAP
    for m in (sys.modules.get("lithocam.robot"), sys.modules.get("lithocam.studio.planner")):
        if m is None:
            continue
        for obj in [m] + [getattr(m, n, None) for n in ("Cell", "CellBackend")]:
            if obj is None:
                continue
            for k, v in list(vars(obj).items()):
                f = v.__func__ if isinstance(v, (staticmethod, classmethod)) else v
                o = getattr(f, "__bench_orig__", None)
                if o is not None:
                    setattr(obj, k, staticmethod(o) if isinstance(v, staticmethod) else o)
    if _CAP is not None:
        _CAP.flush()
    _CAP = None


def _mark(w, orig):
    w.__bench_orig__ = orig
    w.__name__ = getattr(orig, "__name__", "w")
    return w


def _env_cfg():
    d = os.environ.get("LITHOCAM_CAPTURE_DIR")
    return d


def _ensure() -> Optional[_Cap]:
    """The capture of this process, made from the environment on first use (the sitecustomize route)."""
    global _CAP
    if _CAP is None:
        d = _env_cfg()
        if d:
            _CAP = _Cap(d, int(os.environ.get("LITHOCAM_CAPTURE_MAX", "2000") or 2000),
                        os.environ.get("LITHOCAM_CAPTURE_STUDY", "1") != "0")
    return _CAP


# ------------------------------------------------------------------------------------------------ robot patches
def _ext_now(cell, ext):
    """The external-axis values the call runs with (a call with ext=None keeps the last ones)."""
    if not cell.ext_joints:
        return None
    if ext is None:
        return np.array(cell.ext_values, float).copy()
    return np.asarray(ext, float).reshape(len(cell.ext_joints)).copy()


def _flag_one(cell, q, margin, ext):
    """1.0 when cell.in_collision(q) will call the contact test (no pose-cache hit), else 0.0."""
    pf = cell._field(margin)
    if pf is None:
        return 1.0
    ev = _ext_now(cell, ext)
    key = pf.pose_key(np.asarray(q, dtype=np.float64), ev)
    return 0.0 if key in pf.cache else 1.0


def _flags_many(cell, Q, E, margin, certify):
    """Per row of in_collision_many: 1.0 where it calls the contact test; None when the path is not modelled."""
    n = len(Q)
    pf = cell._field(margin)
    if pf is None or not n:
        return np.ones(n)
    if certify and not cell.ext_joints and pf.reach is not None and not cell.pair_margins():
        return None
    out, seen = np.zeros(n), set()
    for i in range(n):
        if cell.ext_joints:
            ev = E[i].reshape(len(cell.ext_joints)) if E is not None else np.asarray(cell.ext_values, float)
        else:
            ev = None
        key = pf.pose_key(Q[i], ev)
        if key in pf.cache or key in seen:
            continue
        seen.add(key)
        out[i] = 1.0
    return out


def patch_robot(m):
    """Wrap the hot calls and the scene-changing calls of lithocam.robot.Cell (see the module docstring)."""
    C0 = getattr(m, "Cell", None)
    if C0 is None or getattr(C0.__dict__.get("in_collision"), "__bench_orig__", None) is not None:
        return
    import math as _m

    def sc_of(cell):
        c = _ensure()
        if c is None:
            return None, None
        sc = c.scene(cell)
        if sc is None:                                  # a cell built before the capture started
            sc = c.new_scene(cell)
            sc.ok = False
            sc.notes.append("cell built before the capture started")
        return c, sc

    o_init = C0.__init__

    def init(self, name, cells_dir=None):
        c = _ensure()
        if c is None:
            return o_init(self, name, cells_dir)
        sc = c.new_scene(self)
        sc.ctor = {"name": name, "cells_dir": c.ser(cells_dir, sc)}
        c.depth += 1
        try:
            o_init(self, name, cells_dir)
        finally:
            c.depth -= 1
    C0.__init__ = _mark(init, o_init)

    def journaled(nm):
        o = C0.__dict__.get(nm)
        if o is None:
            return

        def w(self, *a, **k):
            c, sc = sc_of(self)
            if c is None or c.depth:
                return o(self, *a, **k)
            c.journal(sc, "cell", nm, a, k)
            c.depth += 1
            try:
                r = o(self, *a, **k)
            finally:
                c.depth -= 1
            if sc is not None:
                sc.n_ext = len(self.ext_joints)
            return r
        setattr(C0, nm, _mark(w, o))

    for nm in ("set_body_clearance", "add_rotary_table", "allow_collision", "add_mesh_obstacle",
               "add_convex_obstacle", "add_box_obstacle", "attach_tool", "set_wire_tool", "set_wire_diameter"):
        journaled(nm)

    raw = C0.__dict__["_contact"]
    o_contact = raw.__func__ if isinstance(raw, staticmethod) else raw

    def contact(mgr, state):
        c = _CAP
        if c is not None:
            c.contacts += 1
        return o_contact(mgr, state)
    C0._contact = staticmethod(_mark(contact, o_contact))

    o_one = C0.in_collision

    def one(self, q, margin=0.0, ext=None):
        c, sc = sc_of(self)
        if c is None or c.hot:
            return o_one(self, q, margin, ext)
        sc.n_ext = len(self.ext_joints)
        flag = _flag_one(self, q, margin, ext) if c.lad is not None else None
        ev = _ext_now(self, ext)
        n0 = c.contacts
        c.hot += 1
        try:
            r = o_one(self, q, margin, ext)
        finally:
            c.hot -= 1
        slot = sc.res["contact"].offer()
        if slot is not None:
            sc.res["contact"].put(slot, (np.array(q, float).copy(), ev, float(margin), bool(r), None))
        if c.lad is not None:
            c.lad.last = ([flag], [bool(r)], c.contacts - n0)
        c.tick()
        return r
    C0.in_collision = _mark(one, o_one)

    o_many = C0.in_collision_many

    def many(self, Q, margin=0.0, ext=None, certify=True):
        c, sc = sc_of(self)
        if c is None or c.hot:
            return o_many(self, Q, margin, ext, certify)
        sc.n_ext = len(self.ext_joints)
        Qa = np.asarray(Q, dtype=np.float64).reshape(-1, len(self.joint_names))
        n = len(Qa)
        E = None if ext is None else np.asarray(ext, dtype=np.float64).reshape(n, -1)
        flags = _flags_many(self, Qa, E, margin, certify) if c.lad is not None and n else None
        n0 = c.contacts
        c.hot += 1
        try:
            r = o_many(self, Q, margin, ext, certify)
        finally:
            c.hot -= 1
        res = sc.res["contact"]
        for i in range(n):
            slot = res.offer()
            if slot is not None:
                ev = (E[i].copy() if E is not None else _ext_now(self, None)) if self.ext_joints else None
                res.put(slot, (Qa[i].copy(), ev, float(margin), bool(r[i]), None))
        if c.lad is not None:
            c.lad.last = (None if flags is None else list(flags), [bool(x) for x in r], c.contacts - n0)
        c.tick()
        return r
    C0.in_collision_many = _mark(many, o_many)

    o_sw = C0.in_collision_swept

    def swept(self, qa, qb, margin=0.0, ext_a=None, ext_b=None, self_step=_m.radians(0.5)):
        c, sc = sc_of(self)
        if c is None or c.hot:
            return o_sw(self, qa, qb, margin, ext_a, ext_b, self_step)
        sc.n_ext = len(self.ext_joints)
        ea, eb = _ext_now(self, ext_a), _ext_now(self, ext_b)
        c.hot += 1
        try:
            r = o_sw(self, qa, qb, margin, ext_a, ext_b, self_step)
        finally:
            c.hot -= 1
        slot = sc.res["swept"].offer()
        if slot is not None:
            sc.res["swept"].put(slot, (np.array(qa, float).copy(), np.array(qb, float).copy(), float(margin),
                                       ea, eb, float(self_step), bool(r)))
        c.tick()
        return r
    C0.in_collision_swept = _mark(swept, o_sw)


# ----------------------------------------------------------------------------------------------- planner patches
def _key(q, e=None) -> str:
    b = np.asarray(q, dtype=float).tobytes()
    if e is not None:
        b += np.float64(e).tobytes()
    return hashlib.blake2b(b, digest_size=6).hexdigest()


def _label(c) -> str:
    v = os.environ.get("LITHOCAM_CAPTURE_LABEL")
    if v:
        return v
    for d in (c.dir, os.environ.get("LITHOCAM_STAGE_DIR")):
        if d:
            try:
                return (Path(d) / "label.txt").read_text().strip()[:60]
            except OSError:
                pass
    return ""


def _weights(lad, n):
    """Per row cell.contact calls of the last hot call: exact when the modelled count equals the measured one."""
    last = lad.last
    lad.last = None
    if last is None:
        return [0.0] * n, False
    flags, _, delta = last
    if flags is None or len(flags) != n:
        return [delta / max(n, 1)] * n, False
    s = float(sum(flags))
    if s == delta:
        return [float(x) for x in flags], True
    if s > 0:
        return [float(x) * delta / s for x in flags], False
    return [delta / max(n, 1)] * n, False


def patch_planner(m):
    """Wrap CellBackend (scene journal) and the ladder's lazy loop (S2 recorder) in lithocam.studio.planner."""
    CB = getattr(m, "CellBackend", None)
    if CB is None or getattr(CB.__dict__.get("__init__"), "__bench_orig__", None) is not None:
        return
    o_init = CB.__init__
    sig = inspect.signature(o_init)

    def init(self, *a, **k):
        c = _ensure()
        if c is None:
            return o_init(self, *a, **k)
        c.depth += 1
        try:
            o_init(self, *a, **k)
        finally:
            c.depth -= 1
        sc = c.scene(self.cell)
        if sc is not None:
            b = sig.bind(self, *a, **k)
            sc.kind, sc.journal, sc.ok, sc.notes = "backend", [], True, []
            sc.ctor = {n: c.ser(v, sc) for n, v in b.arguments.items() if n != "self"}
            sc.n_ext = len(self.cell.ext_joints)
    CB.__init__ = _mark(init, o_init)

    for nm in ("set_tool_mode", "set_cutter", "place_part"):
        o = CB.__dict__.get(nm)
        if o is None:
            continue

        def make(nm, o):
            def w(self, *a, **k):
                c = _ensure()
                if c is None or c.depth:
                    return o(self, *a, **k)
                sc = c.scene(self.cell)
                c.journal(sc, "backend", nm, a, k)
                c.depth += 1
                try:
                    return o(self, *a, **k)
                finally:
                    c.depth -= 1
            return _mark(w, o)
        setattr(CB, nm, make(nm, o))

    # ---- the ladder recorder
    c0 = _ensure()
    if c0 is not None and not c0.study:
        return
    o_ladder, o_solve = m.ladder, m._solve_layers
    o_cm, o_c = m.collides_many, m.collides

    def ladder(rungs, backend, *a, **k):
        c = _ensure()
        if c is None or c.lad is not None or not c.study:
            return o_ladder(rungs, backend, *a, **k)
        cell = getattr(backend, "cell", None) or getattr(getattr(backend, "_inner", None), "cell", None)
        sc = None if cell is None else c.scene(cell)
        lad = _Lad(_label(c), None if sc is None else sc.sid)
        c.lad = lad
        n0 = c.contacts
        try:
            res = o_ladder(rungs, backend, *a, **k)
        finally:
            c.lad = None
        if lad.rounds and any(r["q"] for r in lad.rounds):
            c.write_ladder({"v": 1, "pid": c.pid, "label": lad.label, "scene": lad.scene, "rungs": len(rungs),
                            "s": round(time.perf_counter() - lad.t0, 4), "contacts": c.contacts - n0,
                            "missing": len(getattr(res, "missing", []) or []), "capped": len(lad.rounds) >= 500,
                            "rounds": lad.rounds})
        return res
    m.ladder = _mark(ladder, o_ladder)

    def solve(layers, *a, **k):
        res = o_solve(layers, *a, **k)
        c = _CAP
        lad = None if c is None else c.lad
        if lad is not None:
            path = []
            for r, q, n in zip(res.rungs, res.joints, res.node):
                e = layers[r][2]
                path.append([int(r), _key(q, None if e is None else float(e[n]))])
            lad.new_round(path, len(res.missing))
        return res
    m._solve_layers = _mark(solve, o_solve)

    def note(lad, keys, hits, w):
        if not lad.rounds:
            lad.new_round([], 0)
        lad.rounds[-1]["q"].extend([[kk, int(h), round(x, 4)] for kk, h, x in zip(keys, hits, w)])

    def many(backend, Q, E=None):
        c = _CAP
        lad = None if c is None else c.lad
        if lad is None:
            return o_cm(backend, Q, E)
        lad.last = None
        r = o_cm(backend, Q, E)
        Qa = np.asarray(Q, dtype=float)
        w, _ = _weights(lad, len(Qa))
        note(lad, [_key(Qa[i], None if E is None else float(E[i])) for i in range(len(Qa))], list(r), w)
        return r
    m.collides_many = _mark(many, o_cm)

    def one(backend, q, e1=None):
        c = _CAP
        lad = None if c is None else c.lad
        if lad is None:
            return o_c(backend, q, e1)
        lad.last = None
        r = o_c(backend, q, e1)
        w, _ = _weights(lad, 1)
        note(lad, [_key(q, None if e1 is None else float(e1))], [r], w)
        return r
    m.collides = _mark(one, o_c)


# ------------------------------------------------------------------------------------------------------- replay
def _deser(v, d: Path):
    if isinstance(v, dict):
        if "__nd__" in v:
            return np.array(v["__nd__"], dtype=v.get("dtype", "float64"))
        if "__file__" in v:
            return str(d / "files" / v["__file__"])
        if "__tuple__" in v:
            return tuple(_deser(x, d) for x in v["__tuple__"])
        if "__dict__" in v:
            return {_deser(k, d): _deser(x, d) for k, x in v["__dict__"]}
        if "__spindle__" in v:
            from lithocam.studio import spindles
            return spindles.PRESETS[v["__spindle__"]]
        if "__obj__" in v:
            return SimpleNamespace(**{k: _deser(x, d) for k, x in v["__obj__"].items()})
        return v
    if isinstance(v, list):
        return [_deser(x, d) for x in v]
    return v


def load_scenes(d) -> Dict[str, dict]:
    out = {}
    for f in sorted(Path(d).glob("scenes_*.json")):
        out.update(json.loads(f.read_text()))
    return out


def rebuild(d, sc: dict):
    """(cell, backend or None) rebuilt from a scene's journal."""
    d = Path(d)
    if sc["kind"] == "backend":
        from lithocam.studio import planner
        a = {k: _deser(v, d) for k, v in sc["ctor"].items()}
        be = planner.CellBackend(**a)
        cell = be.cell
    else:
        from lithocam.robot import Cell
        be = None
        cell = Cell(sc["ctor"]["name"], cells_dir=_deser(sc["ctor"].get("cells_dir"), d))
    for j in sc["journal"]:
        tgt = be if j["t"] == "backend" else cell
        getattr(tgt, j["m"])(*[_deser(x, d) for x in j["a"]], **{k: _deser(x, d) for k, x in j["k"].items()})
    return cell, be


def _stats(ts):
    if not ts:
        return None, None, None
    q = np.percentile(ts, [25, 50, 75])
    return float(q[1]), float(q[0]), float(q[2])


def _clear_cache(cell):
    pf = getattr(cell, "part_field", None)
    if pf is not None and hasattr(pf, "cache"):
        pf.cache.clear()


def _cpu_run(cell, case, A, i):
    if case == "contact":
        ext = A["E"][i] if A["hasE"][i] else None
        return bool(cell.in_collision(A["Q"][i], float(A["margin"][i]), ext))
    ea = A["Ea"][i] if A["hasEa"][i] else None
    eb = A["Eb"][i] if A["hasEb"][i] else None
    return bool(cell.in_collision_swept(A["qa"][i], A["qb"][i], float(A["margin"][i]), ea, eb,
                                        float(A["self_step"][i])))


def replay(d, repeat=3, max_samples=300, gpu_funcs=None) -> List[dict]:
    """One row per (scene, case): CPU median/IQR per call, equivalence with the captured verdicts, and where a GPU
    function exists its time, its 2x2 table against the CPU verdicts and the effective speed-up."""
    d = Path(d)
    gf = GPU_FUNCS if gpu_funcs is None else gpu_funcs
    rows = []
    for sid, sc in load_scenes(d).items():
        files = {k: d / "s{}_{}.npz".format(sid, k) for k in ("contact", "swept")}
        files = {k: f for k, f in files.items() if f.exists()}
        if not files:
            continue
        base = {"scene": sid, "kind": sc["kind"], "stage": None}
        try:
            if not sc["ok"]:
                raise RuntimeError("; ".join(sc["notes"]) or "scene not recorded")
            cell, be = rebuild(d, sc)
        except Exception as e:  # noqa: BLE001
            for k in files:
                rows.append(dict(base, case=k, valid=False, why="cannot rebuild the scene: {!r}".format(e)[:300]))
            continue
        for case, f in files.items():
            with np.load(f) as z:
                A = {k: z[k] for k in z.files}
            n = len(A["v"])
            idx = np.linspace(0, n - 1, min(n, int(max_samples))).astype(int) if n else []
            mism, per = 0, []
            got = np.zeros(len(idx), np.uint8)
            for j, i in enumerate(idx):
                ts = []
                for r in range(max(int(repeat), 1)):
                    _clear_cache(cell)
                    t = time.perf_counter()
                    v = _cpu_run(cell, case, A, i)
                    ts.append(time.perf_counter() - t)
                    if r == 0:
                        got[j] = v
                if got[j] != A["v"][i]:
                    mism += 1
                per.append(statistics.median(ts))
            med, lo, hi = _stats(per)
            row = dict(base, case=case, n=int(n), sampled=len(idx), cpu_median_s=med, cpu_q25_s=lo, cpu_q75_s=hi,
                       cpu_iqr_s=None if lo is None else hi - lo, mismatches=int(mism), valid=mism == 0,
                       why="" if mism == 0 else "capture invalid: {} of {} CPU verdicts differ".format(mism, len(idx)),
                       contact_share=float(np.mean(got)) if len(got) else None)
            fn = gf.get(case)
            res = None
            if fn is not None and row["valid"]:
                sub = {k: v[idx] for k, v in A.items()}
                res = fn({"cell": cell, "backend": be, "case": case}, sub)     # None: no GPU here, column stays empty
            if res is not None:
                codes, secs = res
                row.update(gpu_table(np.asarray(codes), got, secs, med))
            else:
                row.update(gpu_s=None, speedup=None, effective_speedup=None, false_clears=0, false_flags=0,
                           false_contacts=0, true_contacts=0, true_clears=0, true_flags=0, borderline=0)
            rows.append(row)
    return rows


def gpu_clear_contact(ctx, A):
    """GPU function of the case "contact": the GPU verdict path (lithocam.gpu.clear, what Cell.in_collision_many
    runs) on the captured samples. The switches are read from the environment: LITHOCAM_GPU_SELF (the GPU clears the
    robot-robot pairs too) and LITHOCAM_GPU_CONTACT (the GPU reports certain contacts); the clear pre-filter itself
    is always on here. Code 0 (clear): every world pair proven clear by the GPU, and the self pairs proven clear by the
    GPU (SELF) or found free by Bullet's self check, exactly what in_collision_many returns for a cleared sample.
    Code 1 (contact): the GPU proved some checked pair under its clearance by more than the margin (CONTACT). Code 2
    (borderline: Bullet decides): every other sample. The seconds are the whole filter: mirror poses, kernels, copies
    and the Bullet self checks. None when there is no GPU, no mirror of the scene (Bullet keeps everything), or an
    error. The mirror build is not in the seconds (once per scene, in the first call)."""
    from lithocam.gpu import available
    from lithocam.gpu import clear as GC
    if not available():
        return None
    cell = ctx["cell"]
    Q, margin = np.asarray(A["Q"], float), np.asarray(A["margin"], float)
    hasE = np.asarray(A["hasE"]).astype(bool)
    codes = np.full(len(Q), BORDER, np.uint8)
    if not len(Q):
        return codes, 0.0
    gc = GC.GpuClear(cell)
    gc.spot_share = 0.0
    gc.override = {"self": GC._on(GC.ENV_SELF), "contact": GC._on(GC.ENV_CONTACT)}
    cell.in_collision(Q[0], float(margin[0]), A["E"][0] if hasE[0] else None)         # the cell's managers exist
    secs = 0.0
    try:
        for mg in np.unique(margin):
            for he in (False, True):
                rows = np.flatnonzero((margin == mg) & (hasE == he))
                if not len(rows):
                    continue
                if gc._mirror(float(mg)) is None:
                    return None
                E = np.asarray(A["E"], float)[rows] if he else None
                t0 = time.perf_counter()
                v = gc.verdicts(Q[rows], E, float(mg))
                if v is None:
                    return None
                for k in range(len(rows)):
                    i = rows[k]
                    if v[k] == GC.V_CONTACT:
                        codes[i] = CONTACT
                    elif v[k] == GC.V_CLEAR:
                        codes[i] = CLEAR
                    elif v[k] == GC.V_WORLD:
                        ext = None if E is None else E[k]
                        if cell.ext_joints:
                            cell.ext_values = np.asarray(cell.ext_values if ext is None else ext, float).reshape(-1)
                            cell._solver.setState(cell.joint_names + cell.ext_joints,
                                                  np.concatenate([Q[i], cell.ext_values]))
                        else:
                            cell._solver.setState(cell.joint_names, Q[i])
                        st = cell._solver.getState()
                        if not gc.self_check(st, float(mg)):
                            codes[i] = CLEAR
                secs += time.perf_counter() - t0
    except Exception:  # noqa: BLE001 - no verdicts from a broken GPU path: the column stays empty
        return None
    return codes, secs

GPU_FUNCS["contact"] = gpu_clear_contact


def gpu_clear_swept(ctx, A):
    """GPU function of the case "swept": the GPU swept clear (lithocam.gpu.swept) on the captured segments. Code 0
    (clear) only for a segment the GPU proved clear of every world link by conservative advancement AND whose cast on the
    arm's own pairs (world links disabled) finds nothing (what Cell.in_collision_swept_many returns for a cleared
    segment); code 2 for every other segment. Never code 1. The seconds are the whole filter: poses, kernels, copies and
    the Bullet self casts. None when there is no GPU, no mirror, or an error. The mirror build is not in the seconds."""
    from lithocam.gpu import available
    from lithocam.gpu import clear as GC
    from lithocam.gpu import swept as SW
    if not available():
        return None
    cell = ctx["cell"]
    qa, qb, margin = np.asarray(A["qa"], float), np.asarray(A["qb"], float), np.asarray(A["margin"], float)
    hasA, hasB = np.asarray(A["hasEa"]).astype(bool), np.asarray(A["hasEb"]).astype(bool)
    codes = np.full(len(qa), BORDER, np.uint8)
    if not len(qa):
        return codes, 0.0
    os.environ.setdefault(GC.ENV_SWITCH, "1")
    gs = SW.GpuSwept(cell)
    gs.spot_share = 0.0
    cell.in_collision(qa[0], float(margin[0]), A["Ea"][0] if hasA[0] else None)         # the cell's managers exist
    secs = 0.0
    try:
        gc = GC.GpuClear(cell)
        cell.gpu_clear = gc
        for mg in np.unique(margin):
            for he in (False, True):
                rows = np.flatnonzero((margin == mg) & ((hasA & hasB) == he))
                if not len(rows):
                    continue
                if gc._mirror(float(mg)) is None:
                    return None
                EA = np.asarray(A["Ea"], float)[rows] if he else None
                EB = np.asarray(A["Eb"], float)[rows] if he else None
                t0 = time.perf_counter()
                cert = gs.certify_many(qa[rows], qb[rows], float(mg), EA, EB, force=True)
                if cert is None:
                    return None
                for k in np.flatnonzero(cert):
                    i = rows[k]
                    if not cell._swept_self_contact(gs, qa[i], qb[i], float(mg), None if EA is None else EA[k],
                                                    None if EB is None else EB[k]):
                        codes[i] = CLEAR
                secs += time.perf_counter() - t0
    except Exception:  # noqa: BLE001 - no verdicts from a broken GPU path: the column stays empty
        return None
    return codes, secs


GPU_FUNCS["swept"] = gpu_clear_swept


def gpu_table(codes, cpu_v, seconds, cpu_med) -> dict:
    """The 2x2 verdict table of a GPU function against the CPU verdicts (cpu_v: 1 contact). Codes: 0 clear, 1
    contact, 2 borderline; only code 0 is a clear, so a code 0 on a CPU contact is a false clear."""
    codes, cpu_v = np.asarray(codes), np.asarray(cpu_v).astype(bool)
    n = max(len(cpu_v), 1)
    g_clear, g_contact = codes == CLEAR, codes == CONTACT
    fc = int(np.count_nonzero(g_clear & cpu_v))
    row = {"false_clears": fc, "true_clears": int(np.count_nonzero(g_clear & ~cpu_v)),
           "true_flags": int(np.count_nonzero(~g_clear & cpu_v)), "false_flags": int(np.count_nonzero(~g_clear & ~cpu_v)),
           "false_contacts": int(np.count_nonzero(g_contact & ~cpu_v)),
           "true_contacts": int(np.count_nonzero(g_contact & cpu_v)),
           "borderline": int(np.count_nonzero(codes == BORDER)), "gpu_s": float(seconds) / n}
    row["speedup"] = None if not row["gpu_s"] or not cpu_med else cpu_med / row["gpu_s"]
    eff = row["gpu_s"] + (row["borderline"] / n) * (cpu_med or 0.0)
    row["effective_speedup"] = None if not eff or not cpu_med else cpu_med / eff
    return row


def gate(rows) -> dict:
    """The gate: no false clear and no false contact anywhere; a case whose capture does not replay bit-exact is
    reported and does not pass either."""
    bad = [r for r in rows if r.get("false_clears")]
    badc = [r for r in rows if r.get("false_contacts")]
    inv = [r for r in rows if r.get("valid") is False]
    reasons = ["{} {}: {} false clears".format(r["scene"], r["case"], r["false_clears"]) for r in bad]
    reasons += ["{} {}: {} false contacts".format(r["scene"], r["case"], r["false_contacts"]) for r in badc]
    reasons += ["{} {}: {}".format(r["scene"], r["case"], r.get("why", "capture invalid")) for r in inv]
    return {"ok": not reasons, "false_clears": int(sum(r.get("false_clears", 0) for r in rows)),
            "false_contacts": int(sum(r.get("false_contacts", 0) for r in rows)), "reasons": reasons}


def _us(v):
    return "n/a" if v is None else "{:.1f}".format(v * 1e6)


def stages_md(rows, meta=None, profile=None) -> str:
    """STAGES.md: one row per (scene, case), and the ranked stages when a profile was given."""
    meta = meta or {}
    g = gate(rows)
    out = ["# STAGES", "", "Written by tools/bench_stages.py. {}".format(
        " ".join("{}: {}.".format(k, v) for k, v in meta.items())), "",
        "Gate (no false clear, no false contact, every capture replays bit exact): **{}**. False clears: {}. "
        "False contacts: {}.".format("PASS" if g["ok"] else "FAIL", g["false_clears"], g["false_contacts"]), ""]
    if g["reasons"]:
        out += ["Reasons: " + "; ".join(g["reasons"]), ""]
    out += ["| scene | case | sampled | CPU median us | CPU IQR us | GPU us | speed-up | effective | true clear | "
            "false clear | true contact | false contact | true flag | false flag | borderline | equal |",
            "|" + "---|" * 16]
    for r in rows:
        f = lambda v: "n/a" if v is None else "{:.2f}".format(v)  # noqa: E731
        out.append("| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
            r["scene"], r["case"], r.get("sampled", ""), _us(r.get("cpu_median_s")), _us(r.get("cpu_iqr_s")),
            _us(r.get("gpu_s")), f(r.get("speedup")), f(r.get("effective_speedup")), r.get("true_clears", 0),
            r.get("false_clears", 0), r.get("true_contacts", 0), r.get("false_contacts", 0), r.get("true_flags", 0),
            r.get("false_flags", 0), r.get("borderline", 0),
            "yes" if r.get("valid") else "NO: " + str(r.get("why", ""))))
    if profile:
        out += ["", "## Ranked stages (bench.json)", "", profile_text(profile)]
    return "\n".join(out) + "\n"


# --------------------------------------------------------------------------------------------------------- S2
def read_ladders(d) -> List[dict]:
    recs = []
    for f in sorted(Path(d).glob("ladder_*.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                recs.append(json.loads(line))
    return recs


def oracle_replay(rec) -> dict:
    """One ladder call replayed with a perfect contact oracle. The oracle knows every recorded verdict (the table
    key -> hit, cell.contact calls). In its order the ladder puts the final path first and Bullet checks only that
    path's nodes (each must be confirmed by Bullet): their cell.contact calls are all it spends. The calls the real
    loop spent on the rest are saved: on colliding nodes, and on clear nodes of abandoned paths."""
    truth: Dict[str, tuple] = {}
    total = hit_w = 0.0
    queries = 0
    for rd in rec["rounds"]:
        for key, hit, w in rd["q"]:
            queries += 1
            total += w
            if hit:
                hit_w += w
            truth.setdefault(key, (hit, w))
    final = rec["rounds"][-1]["path"] if rec["rounds"] else []
    fkeys = {k for _, k in final}
    needed = sum(truth[k][1] for k in fkeys if k in truth and not truth[k][0])
    unclean = any(truth.get(k, (0, 0))[0] for k in fkeys)
    clear_off = sum(w for k, (h, w) in truth.items() if not h and k not in fkeys)
    return {"queries": queries, "contacts": total, "measured": float(rec.get("contacts", 0)), "oracle_contacts": needed,
            "saved": total - needed,
            "on_hits": hit_w, "on_clear_off_final": clear_off, "rounds": len(rec["rounds"]),
            "final_path": len(final), "unclean": bool(unclean or rec.get("capped") or rec.get("missing"))}


def ladder_study(d, threshold=0.2) -> dict:
    """The S2 bound per case (the label the run set, else the scene) and overall, with the gate verdict."""
    per: Dict[str, dict] = {}
    for rec in read_ladders(d):
        r = oracle_replay(rec)
        key = rec.get("label") or ("scene " + str(rec.get("scene")))
        a = per.setdefault(key, {"ladders": 0, "queries": 0, "contacts": 0.0, "measured": 0.0, "oracle_contacts": 0.0, "saved": 0.0,
                                 "on_hits": 0.0, "on_clear_off_final": 0.0, "rounds": 0, "unclean": 0, "ladder_s": 0.0,
                                 "per_ladder": []})
        a["ladders"] += 1
        for k in ("queries", "contacts", "measured", "oracle_contacts", "saved", "on_hits", "on_clear_off_final",
                  "rounds"):
            a[k] += r[k]
        a["unclean"] += int(r["unclean"])
        a["ladder_s"] += rec.get("s", 0.0)
        if r["contacts"] > 0:
            a["per_ladder"].append(r["saved"] / r["contacts"])
    tot = {"ladders": 0, "queries": 0, "contacts": 0.0, "measured": 0.0, "oracle_contacts": 0.0, "saved": 0.0, "on_hits": 0.0,
           "on_clear_off_final": 0.0, "unclean": 0}
    for a in per.values():
        for k in tot:
            tot[k] += a[k]
    out = {"threshold": threshold, "cases": {}, "total": tot}
    for key, a in list(per.items()) + [("ALL", tot)]:
        frac = a["saved"] / a["contacts"] if a["contacts"] > 0 else None
        row = {k: (round(v, 2) if isinstance(v, float) else v) for k, v in a.items() if k != "per_ladder"}
        row["saved_share"] = None if frac is None else round(frac, 4)
        pl = a.get("per_ladder")
        row["median_ladder_saved_share"] = round(float(np.median(pl)), 4) if pl else None
        row["gate"] = None if frac is None else bool(frac >= threshold)
        row["verdict"] = ("no cell.contact calls recorded" if frac is None else
                          "S4 worth doing" if frac >= threshold else "S4 not worth doing")
        if key == "ALL":
            out["all"] = row
        else:
            out["cases"][key] = row
    return out


def ladder_md(st) -> str:
    out = ["# Ladder oracle study (S2)", "",
           "Upper bound of the cell.contact calls a perfect check order could save in the lazy ladder. Gate: saved "
           "share >= {:.0%} of the ladder's cell.contact calls.".format(st["threshold"]), "",
           "| case | ladders | queries | cell.contact calls | oracle calls | saved | on colliding | on abandoned "
           "paths | median per ladder | unclean | verdict |", "|" + "---|" * 11]
    rows = list(st["cases"].items()) + [("ALL", st["all"])]
    for k, r in rows:
        pct = lambda v: "n/a" if v is None else "{:.1%}".format(v)  # noqa: E731
        out.append("| {} | {} | {} | {:.0f} | {:.0f} | {} | {:.0f} | {:.0f} | {} | {} | {} |".format(
            k, r["ladders"], r["queries"], r["contacts"], r["oracle_contacts"], pct(r["saved_share"]), r["on_hits"],
            r["on_clear_off_final"], pct(r["median_ladder_saved_share"]), r["unclean"], r["verdict"]))
    return "\n".join(out) + "\n"


# -------------------------------------------------------------------------------------------------------- rank
# mechanism (stage_poll) -> (stage, what, GPU fit, hours (the plan's middle value), cap: the share of its process seconds
# an optimistic GPU or CPU path might save, a planning assumption and not a measurement)
STAGE_MAP = {
    "cell.contact": ("S4", "contact pre-sort of the lazy ladder", "medium-high as pre-sort", 27.0, 0.20),
    "collide.many": ("S4", "the lazy loop around the Bullet test", "low", 27.0, 0.0),
    "cell.swept": ("S6", "tier-3 edge checks (swept)", "medium", 30.0, 0.30),
    "tree": ("S6", "tier-3 tree search", "medium-high", 30.0, 0.30),
    "shortcut": ("S6", "tier-3 shortcut", "medium-high", 30.0, 0.30),
    "verify": ("S6", "link verification", "none (referee)", 30.0, 0.0),
    "ik.layer": ("S3", "batched IK of the ladder layers", "high", 18.0, 0.80),
    "ik.mask": ("S3", "posture IK masks", "high", 18.0, 0.80),
    "posture": ("S3", "posture planning", "medium", 18.0, 0.30),
    "posture.mask": ("S3", "posture IK masks", "high", 18.0, 0.80),
    "ladder.dp": ("R10", "ladder least-cost run (C++)", "low", 8.0, 0.10),
    "ladder.edge": ("R10", "ladder edge weights (C++)", "low", 8.0, 0.10),
    "ladder": ("R10", "ladder Python around its calls", "low", 8.0, 0.10),
    "rough_chain": ("W2", "roughing chain (cache it)", "medium", 9.0, 0.50),
    "occupancy": ("S7", "part occupancy", "medium", 8.0, 0.50),
    "edt": ("S7", "part EDT (integer, bit exact)", "high", 8.0, 0.80),
    "mesh.closest": ("S7", "mesh closest-point queries", "medium", 8.0, 0.50),
    "stock.edt": ("S7", "stone EDT", "high", 8.0, 0.80),
    "stock.freecubes": ("S7", "free cubes of the stone", "medium", 8.0, 0.50),
    "stock.lower_bound": ("S7", "stone lower bounds", "medium", 8.0, 0.50),
    "stock.excess": ("S7", "stone excess", "medium", 8.0, 0.50),
    "guard.query": ("S8", "cutter guard mesh query", "medium (pre-sort)", 8.0, 0.30),
    "guard": ("S8", "cutter guard", "medium (pre-sort)", 8.0, 0.30),
    "guard.poses": ("S8", "cutter guard poses", "low", 8.0, 0.10),
    "cutter.gap": ("S8", "stone guard cylinder gap", "vectorize on CPU", 8.0, 0.50),
}


def profile_rank(bench, workers=None, oracle=None) -> List[dict]:
    """Rows ranked by the wall saving per hour of work, from a bench.json (bench_planner.py full). Process saving =
    seconds x cap (S4 takes the S2 bound when `oracle` is given); wall saving = process saving / workers, which
    assumes the saving spreads over the workers evenly (setup 1's band can bound the wall: a lower limit of the
    caveat, not of the saving)."""
    b = bench if isinstance(bench, dict) else json.loads(Path(bench).read_text())
    w = workers or int(((b.get("environment") or {}).get("env") or {}).get("LITHOCAM_WORKERS") or 2)
    cap_s4 = None
    if oracle:
        o = oracle if isinstance(oracle, dict) else json.loads(Path(oracle).read_text())
        cap_s4 = (o.get("all") or {}).get("saved_share")
    rows = []
    for label, rk in (b.get("ranked") or {}).items():
        for m in rk.get("mechanisms", []):
            st = STAGE_MAP.get(m["mechanism"])
            if st is None:
                continue
            stage, what, fit, hours, cap = st
            if m["mechanism"] == "cell.contact" and cap_s4 is not None:
                cap = cap_s4
            proc = m["seconds"] * cap
            rows.append({"label": label, "mechanism": m["mechanism"], "stage": stage, "what": what, "fit": fit,
                         "seconds": m["seconds"], "share": m.get("share"), "cap": cap, "process_saving_s": round(proc, 1),
                         "wall_saving_s": round(proc / max(w, 1), 1), "hours": hours,
                         "wall_saving_per_hour": round(proc / max(w, 1) / hours, 2)})
    rows.sort(key=lambda r: -r["wall_saving_per_hour"])
    return rows


def profile_text(rows) -> str:
    out = ["| label | mechanism | stage | fit | seconds | cap | process saving s | wall saving s | hours | wall s per hour |",
           "|" + "---|" * 10]
    for r in rows:
        out.append("| {label} | {mechanism} | {stage} | {fit} | {seconds} | {cap:.2f} | {process_saving_s} | "
                   "{wall_saving_s} | {hours} | {wall_saving_per_hour} |".format(**r))
    return "\n".join(out)


# --------------------------------------------------------------------------------------------------- the fixture
def build_fixture(tmp, prefilter=True, block=((-120.0, -30.0, 60.0), (-70.0, 30.0, 150.0))):
    """A small ur10e cell with a block beside the tool (the shank test's scene) and poses around it: (backend, work,
    spindle, tcp inverse, tool). Needs tesseract-robotics and the core."""
    from lithocam.studio import planner, program, spindles
    from lithocam.studio.core import lc
    if not hasattr(lc, "build_part_field"):
        raise RuntimeError("core without build_part_field")
    tmp = Path(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    P = np.array([100.0, 60.0, 120.0])
    lo, hi = P + np.array(block[0]), P + np.array(block[1])
    V = [[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
    obj = tmp / "block.obj"
    obj.write_text("o block\n" + "".join("v {} {} {}\n".format(*v) for v in V) +
                   "f 1 2 3\nf 1 3 4\nf 1 4 5\nf 1 5 6\nf 1 6 7\nf 1 7 8\n", encoding="ascii")
    work = np.eye(4)
    work[:3, 3] = [0.55, -0.1, 0.0]
    sp = spindles.PRESETS["cm_pds"]
    be = planner.CellBackend("ur10e", program.CELLS, sp, str(obj), work, None, part_convex=True, prefilter=prefilter)
    be.set_tool_mode("spindle")
    inv = np.linalg.inv(sp.tcp(spindles.stickout(SimpleNamespace(stickout=45.0, id="T1"))))
    return be, work, sp, inv, P


def _rz(a):
    c, s = math.cos(a), math.sin(a)
    R = np.eye(4)
    R[:2, :2] = [[c, -s], [s, c]]
    return R


def fixture_rungs(work, inv, P, n_rungs=14, n_cand=8, seed=7):
    """Ladder rungs along a line through the block's neighbourhood: n_cand candidate poses per rung (spins and small
    tilts of the down pose)."""
    from lithocam.studio import program
    rng = np.random.default_rng(seed)
    rungs = []
    for k in range(n_rungs):
        p = P + [-30.0 + 8.0 * k, -5.0 + 2.0 * k, 0.0]
        cand = []
        for c in range(n_cand):
            T = program.down_pose(work, p) @ _rz(2 * math.pi * c / n_cand) @ inv
            a, b = rng.normal(0, 0.12, 2)
            T = T.copy()
            T[:3, :3] = T[:3, :3] @ (_rz(a)[:3, :3])
            cand.append(T)
        rungs.append(np.asarray(cand))
    return rungs


def run_fixture(out, n_ladders=6, n_contact=150, n_swept=40, tmp=None, seed=11):
    """Capture a small fixture in process: contact and swept calls on poses around the block and a few ladders.
    Returns the capture directory."""
    out = Path(out)
    tmp = Path(tmp) if tmp else out / "fixture_files"
    cap = install_capture(out, cap_max=max(n_contact, n_swept, 50), study=True)
    try:
        be, work, sp, inv, P = build_fixture(tmp)
        rng = np.random.default_rng(seed)
        qs = []
        for _ in range(n_contact * 6):
            p = P + rng.normal(0, 1, 3) * [25.0, 25.0, 25.0] + [0.0, 0.0, 10.0]
            from lithocam.studio import program
            T = program.down_pose(work, p) @ _rz(rng.uniform(0, 2 * math.pi)) @ inv
            for q in be.cell.ik(T)[:2]:
                qs.append(np.asarray(q, float))
            if len(qs) >= n_contact:
                break
        qs = qs[:n_contact]
        for q in qs[: n_contact // 2]:
            be.in_collision(q)
        be.cell.in_collision_many(np.asarray(qs[n_contact // 2:]), certify=False)
        for i in range(min(n_swept, len(qs) - 1)):
            be.in_collision_swept(qs[i], qs[i] + (qs[i + 1] - qs[i]) * 0.05)
        from lithocam.studio import planner
        for s in range(n_ladders):
            rungs = fixture_rungs(work, inv, P, seed=7 + s)
            planner.ladder(rungs, be, seed=np.zeros(6))
    finally:
        cap.flush()
        uninstall_capture()
    return out


# ---------------------------------------------------------------------------------------------------------- CLI
def _write_outputs(rows, out_dir, meta=None, profile=None):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "replay.json").write_text(json.dumps({"rows": rows, "gate": gate(rows), "meta": meta or {}},
                                                    indent=1, default=str))
    (out_dir / "STAGES.md").write_text(stages_md(rows, meta, profile))


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "--profile":
        argv[0] = "profile"
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("capture")
    c.add_argument("--out", required=True)
    c.add_argument("--max", type=int, default=2000)
    c.add_argument("--no-study", action="store_true")
    c.add_argument("--label", default="")
    c.add_argument("cmd_line", nargs=argparse.REMAINDER)
    f = sub.add_parser("fixture")
    f.add_argument("--out", required=True)
    r = sub.add_parser("replay")
    r.add_argument("dir")
    r.add_argument("--repeat", type=int, default=3)
    r.add_argument("--max-samples", type=int, default=300)
    r.add_argument("--out-dir", default="")
    ld = sub.add_parser("ladder")
    ld.add_argument("dir")
    ld.add_argument("--threshold", type=float, default=0.2)
    ld.add_argument("--out-dir", default="")
    t = sub.add_parser("table")
    t.add_argument("dir")
    p = sub.add_parser("profile")
    p.add_argument("bench")
    p.add_argument("--oracle", default="")
    p.add_argument("--workers", type=int, default=0)
    a = ap.parse_args(argv)
    if a.cmd == "capture":
        cmd = [x for x in a.cmd_line if x != "--"] if a.cmd_line and a.cmd_line[0] == "--" else a.cmd_line
        if not cmd:
            ap.error("capture needs a command after --")
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ)
        env["LITHOCAM_CAPTURE_DIR"] = str(out.resolve())
        env["LITHOCAM_CAPTURE_MAX"] = str(a.max)
        env["LITHOCAM_CAPTURE_STUDY"] = "0" if a.no_study else "1"
        env["LITHOCAM_WORKERS"] = "1"
        if a.label:
            env["LITHOCAM_CAPTURE_LABEL"] = a.label
        env["PYTHONPATH"] = os.pathsep.join([str(HERE / "stage_poll")] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
        flags = 0x00004000 if sys.platform == "win32" else 0         # BELOW_NORMAL_PRIORITY_CLASS: another job runs
        rc = subprocess.call(cmd, env=env, creationflags=flags)
        print("capture: exit {}; files in {}".format(rc, out))
        return rc
    if a.cmd == "fixture":
        run_fixture(a.out)
        print("fixture captured into", a.out)
        return 0
    if a.cmd == "replay":
        rows = replay(a.dir, a.repeat, a.max_samples)
        _write_outputs(rows, a.out_dir or a.dir)
        g = gate(rows)
        print(stages_md(rows))
        return 0 if g["ok"] else 1
    if a.cmd == "ladder":
        st = ladder_study(a.dir, a.threshold)
        o = Path(a.out_dir or a.dir)
        o.mkdir(parents=True, exist_ok=True)
        (o / "ladder_study.json").write_text(json.dumps(st, indent=1))
        (o / "LADDER_ORACLE.md").write_text(ladder_md(st))
        print(ladder_md(st))
        return 0
    if a.cmd == "table":
        j = json.loads((Path(a.dir) / "replay.json").read_text())
        (Path(a.dir) / "STAGES.md").write_text(stages_md(j["rows"], j.get("meta")))
        return 0
    rows = profile_rank(a.bench, a.workers or None, a.oracle or None)
    print(profile_text(rows))
    return 0


if __name__ == "__main__":
    if str(HERE.parent / "src") not in sys.path:
        sys.path.insert(0, str(HERE.parent / "src"))
    sys.exit(main())
