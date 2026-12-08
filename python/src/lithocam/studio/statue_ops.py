# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Studio steps for a statue on a turntable (lithocam.statue): roughing per setup on the leftover stock, 5-axis ball
finishing on the mesh, rest and pencil with a tapered ball, and V-tool feature tracing.

Every generator follows the cam.py contract, f(tris, mesh, tool, stock, **params) -> moves (kind, point mm in the
part frame, tool axis[, {"e1": deg}]), and registers itself in cam.GENERATORS (cam.py imports this module last).

The table. A setup's axis faces the robot once the table turns to its angle (`facing_deg`: direction from the table
axis to the robot base in the work frame). Two ways to run the table:

  table "index": the step emits only the passes whose table angle falls in the sector of `table_deg`
                 (`sector_deg` wide); the program puts a setup step (yaw = table_deg) before it, which posts the table
                 index (operator stop, PLC request and wait, or an E1 move);
  table "e1":    the table is a coordinated axis: every move carries its table angle, which follows the azimuth of
                 the tool axis (smoothed, rate limited, kept inside the E1 limits), so the arm works on the side that
                 faces it. studio.program.expand posts the angle per move (RAPID, KRL).

The planning results are cached per part, stock and parameters, so the steps of one program share one plan (the
roughing chain carves one leftover stock through all its setups) and a second expansion costs nothing. REPORTS holds
the planner's numbers of the last call per step (leftover, refusals, stickout, gouge, dropped points).
"""
from __future__ import annotations

import dataclasses
import hashlib
import importlib.util
import io
import json
import math
import os
import pickle
import time
import weakref
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .. import decisions as _dec
from .. import statue as S
from ..sdfstock import SdfStock
from . import cam
from . import stock_guard as _stock_guard

REPORTS: Dict[str, dict] = {}
_CACHE: Dict[str, object] = {}
_CACHE_MAX = 48        # plans kept per process (the ladder adds a leftover and a plan per tool and band)


def _key(*parts) -> str:
    h = hashlib.sha1()
    for p in parts:
        if isinstance(p, np.ndarray):
            h.update(np.ascontiguousarray(p).tobytes())
        else:
            h.update(json.dumps(p, sort_keys=True, default=str).encode("utf-8"))
    return h.hexdigest()


def _cached(key, fn):
    if key not in _CACHE:
        if len(_CACHE) >= _CACHE_MAX:
            _CACHE.pop(next(iter(_CACHE)))
        _CACHE[key] = fn()
    return _CACHE[key]


# ---------------------------------------------------------------- plans shared between processes
# The steps of one program are generated in separate worker processes, and _CACHE is per process: every rest and
# trace step generated the passes of all the tools before it again to get their leftover (measured 2026-11-22 on
# the head and fold Detail: pass generation 34 % of the worker seconds). The pass plan of a step and the leftover of
# a chain are therefore also kept as files, keyed on the same cache key plus a stamp of the code that made them
# (the bytes of statue.py and statue_ops.py and the core module's file). A process that needs a plan another
# process is making waits for it (a lock file created exclusively names the maker). The arrays are stored as
# float64 as they are, so a plan read back equals the plan computed, bit for bit.
# LITHOCAM_PLAN_CACHE: a folder; "0" turns the files off (every process computes its own, as before); unset: the
# folder lithocam_plan_cache in the system temp folder. Files older than PLAN_CACHE_DAYS are removed on first use.
PLAN_CACHE_DAYS = 7.0
PLAN_CACHE_WAIT_S = 7200.0     # longest wait for another process's plan before computing it here
PLAN_CACHE_COUNTS = {"hits": 0, "made": 0, "waited": 0, "off": 0}
_plan_state: Dict[str, object] = {}


def _plan_cache_dir() -> Optional[Path]:
    v = os.environ.get("LITHOCAM_PLAN_CACHE", "").strip()
    if v.lower() in ("0", "off", "false", "no"):
        return None
    if _plan_state.get("dir_for") == v:
        return _plan_state["dir"]
    import tempfile
    d = Path(v) if v and v != "1" else Path(tempfile.gettempdir()) / "lithocam_plan_cache"
    try:
        d.mkdir(parents=True, exist_ok=True)
        now = time.time()
        for f in d.iterdir():
            if f.suffix in (".npz", ".lock", ".tmp") and now - f.stat().st_mtime > PLAN_CACHE_DAYS * 86400.0:
                f.unlink()
    except OSError:
        d = None
    _plan_state["dir_for"], _plan_state["dir"] = v, d
    return d


def _code_stamp() -> str:
    """A hash of the code a plan depends on: this file, lithocam/statue.py and the core module's file (size and
    time). A change of any of them makes every stored plan unreachable."""
    if "stamp" not in _plan_state:
        h = hashlib.sha1()
        for f in (Path(__file__), Path(S.__file__)):
            h.update(f.read_bytes())
        try:
            from .core import lc
            st = Path(lc.__file__).stat()
            h.update("{}:{}".format(st.st_size, st.st_mtime_ns).encode())
        except Exception:  # noqa: BLE001 - no core: the Python files alone
            pass
        _plan_state["stamp"] = h.hexdigest()
    return _plan_state["stamp"]


def _pid_alive(pid: int) -> bool:
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes
        h = ctypes.windll.kernel32.OpenProcess(0x1000, False, int(pid))
        if not h:
            return False
        code = wintypes.DWORD()
        ctypes.windll.kernel32.GetExitCodeProcess(h, ctypes.byref(code))
        ctypes.windll.kernel32.CloseHandle(h)
        return code.value == 259
    try:
        os.kill(int(pid), 0)
        return True
    except OSError:
        return False


def _shared(key: str, fn, dump, load):
    """fn()'s value through the plan files: read when another process stored it, else computed here and stored.
    dump(value) -> {name: array}; load({name: array}) -> value. A file that cannot be read is computed again."""
    d = _plan_cache_dir()
    if d is None:
        PLAN_CACHE_COUNTS["off"] += 1
        return fn()
    f = d / (_key("plan", key, _code_stamp()) + ".npz")
    lock = f.with_suffix(".lock")
    t0 = time.time()
    waited = False
    while True:
        if f.is_file():
            try:
                with np.load(str(f), allow_pickle=False) as z:
                    val = load({k: z[k] for k in z.files})
                PLAN_CACHE_COUNTS["hits"] += 1
                return val
            except Exception:  # noqa: BLE001 - a damaged file: made again below
                try:
                    f.unlink()
                except OSError:
                    pass
        try:
            fd = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, str(os.getpid()).encode())
            os.close(fd)
            break                                   # this process makes it
        except FileExistsError:
            try:
                pid = int(lock.read_text().strip() or 0)
            except (OSError, ValueError):
                pid = 0
            if (pid and not _pid_alive(pid)) or time.time() - t0 > PLAN_CACHE_WAIT_S:
                try:
                    lock.unlink()                   # the maker is gone (or too slow): take over
                except OSError:
                    pass
                continue
            if not waited:
                waited = True
                PLAN_CACHE_COUNTS["waited"] += 1
            time.sleep(0.25)
        except OSError:
            return fn()                             # the folder cannot be written: as without it
    try:
        val = fn()
        tmp = f.with_suffix(".{}.tmp".format(os.getpid()))
        try:
            with open(tmp, "wb") as out:
                np.savez(out, **dump(val))
            os.replace(tmp, f)
        except OSError:
            pass
        PLAN_CACHE_COUNTS["made"] += 1
        return val
    finally:
        try:
            lock.unlink()
        except OSError:
            pass


def _file_stamp(path: str) -> list:
    """[SHA-256 of the bytes] of a file a plan depends on ([] without one, [path] when it cannot be read): a file
    rewritten under its name, even with its size and time kept, is another stamp."""
    if not path:
        return []
    sha = file_sha256(path)
    return [path] if sha == "unreadable" else [sha]


def _dump_passes(val) -> dict:
    passes, rep = val
    n = np.array([len(q.tips) for q in passes], np.int64)
    cat = lambda a: (np.concatenate(a) if a else np.zeros((0, 3)))        # noqa: E731
    gaps = [q.gap is not None for q in passes]
    return {"n": n, "tips": cat([np.asarray(q.tips, float) for q in passes]),
            "axes": cat([np.asarray(q.axes, float) for q in passes]),
            "centres": cat([np.asarray(q.centres, float) for q in passes]),
            "closed": np.array([bool(q.closed) for q in passes], bool), "has_gap": np.array(gaps, bool),
            "gap": (np.concatenate([np.asarray(q.gap, float) for q in passes if q.gap is not None])
                    if any(gaps) else np.zeros(0)),
            "family": np.array([str(q.family) for q in passes], dtype=np.str_) if len(passes) else np.zeros(0, "U1"),
            "rep": np.array(json.dumps(rep, default=float))}


def _load_passes(z: dict):
    n = z["n"]
    o = np.r_[0, np.cumsum(n)]
    og = np.r_[0, np.cumsum(np.where(z["has_gap"], n, 0))]
    out = []
    for k in range(len(n)):
        a, b = int(o[k]), int(o[k + 1])
        gap = z["gap"][int(og[k]):int(og[k + 1])].copy() if z["has_gap"][k] else None
        out.append(S.Pass(z["tips"][a:b].copy(), z["axes"][a:b].copy(), z["centres"][a:b].copy(),
                          str(z["family"][k]), bool(z["closed"][k]), gap))
    return out, json.loads(str(z["rep"]))


# The parts this process has seen, by mesh key (not side state: a process-local cache like _CACHE). A step's model is
# named in _LAST_STEP by plain data (_model_ref), so a worker's generator writes can be carried to the parent exactly
# (studio.sidestate); the process that plans the step rebuilds the model from these triangles when it lacks it.
_PART_TRIS: Dict[str, np.ndarray] = {}
_NOTED: List[np.ndarray] = []          # parts noted by studio.program (note_part), keyed on first use
_PARTS_MAX = 4


def _remember_part(k: str, tris: np.ndarray) -> None:
    if k not in _PART_TRIS and len(_PART_TRIS) >= _PARTS_MAX:
        _PART_TRIS.pop(next(iter(_PART_TRIS)))
    _PART_TRIS[k] = tris


def note_part(tris) -> None:
    """The triangles a statue generator of this expansion gets (studio.program calls it before generating or taking
    a worker's moves): the planning can rebuild the step's model here when the generator ran in a worker."""
    if not any(t is tris for t in _NOTED):
        _NOTED.append(tris)
        del _NOTED[:-_PARTS_MAX]


def _mesh(tris):
    tris = np.asarray(tris, float).reshape(-1, 3, 3)
    k = _key("mesh", tris)
    _remember_part(k, tris)
    return k, _cached(k, lambda: S.weld(tris))


def _model_args(table_radius, table_height, field_cell, field_max, query_h=0.0) -> list:
    return [float(table_radius), float(table_height), float(field_cell), float(field_max), float(query_h)]


def _model(tris, table_radius, table_height, field_cell, field_max, query_h=0.0):
    mk, (V, F) = _mesh(tris)
    k = _key("model", mk, table_radius, table_height, field_cell, field_max, query_h)
    return k, _cached(k, lambda: S.make_model(V, F, float(table_radius), float(table_height), float(field_cell),
                                              float(field_max), float(query_h)))


def _model_ref(tris, p) -> dict:
    """The step's model (_model_of) named by plain data: model key, mesh key and the model arguments."""
    args = _model_args(*_model_of_args(p))
    mk, _ = _mesh(tris)
    return {"model": _key("model", mk, *args), "mesh": mk, "args": args}


def _resolve_model(ref: dict):
    """The model a _model_ref names: from this process's cache, else rebuilt from a part this process has seen
    (_mesh, note_part). Raises when the part is not known here (the step was generated elsewhere and no part was
    noted): never a silent skip of the checks that need it."""
    m = _CACHE.get(ref["model"])
    if m is not None:
        return m
    tris = _PART_TRIS.get(ref["mesh"])
    if tris is None:
        for t in list(_NOTED):
            t3 = np.asarray(t, float).reshape(-1, 3, 3)
            k = _key("mesh", t3)
            _remember_part(k, t3)
            if k == ref["mesh"]:
                tris = t3
                break
    if tris is None:
        raise RuntimeError("statue step model {} is not available in this process (part not noted)".format(
            ref["model"][:12]))
    k, m = _model(tris, *ref["args"])
    if k != ref["model"]:
        raise RuntimeError("statue step model key mismatch on rebuild")
    return m


# The reference mesh (2026-11-21, planner4 item 5). A statue is planned on a decimated mesh (statue.decimate; on the
# example statue at 0.6 mm the planning mesh lies up to 1.150 mm inside the scan), and until now the cutter guard
# and the leftover figures were taken against that planning mesh. A step parameter `reference` (the path of an STL
# of the part as scanned, same frame and units as the part) names the mesh the verdicts are for: the cutter guard
# (links, lead-outs, the V-tool gouge lift and check), the posted chord check, and the leftover areas a rest step
# reports. The passes themselves (slices, axes, the rest region) stay on the planning mesh. Without the parameter
# nothing changes.
def _reference_path(p) -> str:
    v = str(p.get("reference", "") or "").strip()
    return S.expand_data_path(v) if "${LITHOCAM_DATA}" in v else v


def _reference_model(path: str, args):
    """(key, model) of the reference mesh at `path` with the step's model arguments (the table, the field cell);
    cached on the path and its bytes (SHA-256)."""
    f = Path(path)
    if not f.is_file():
        raise ValueError("statue step: the reference mesh '{}' is not a file".format(path))
    k = _key("refmodel", str(f.resolve()), file_sha256(str(f)), list(args))

    def run():
        V, F = S.weld(np.asarray(cam.load_stl(str(f)), float).reshape(-1, 3, 3))
        return S.make_model(V, F, *[float(a) for a in args])
    return k, _cached(k, run)


def _check_model(tris, p):
    """The model the step's verdicts are for: the reference mesh when the step names one, else the planning mesh."""
    path = _reference_path(p)
    if path:
        return _reference_model(path, _model_args(*_model_of_args(p)))[1]
    return _model_of(tris, p)[1]


def _guard_model(ref: dict):
    """The model of a guard or chord entry of _LAST_STEP: its reference mesh when it names one, else the planning
    model (_resolve_model)."""
    if ref.get("reference"):
        return _reference_model(ref["reference"], ref["args"])[1]
    return _resolve_model(ref)


def _cutter_data(cutter) -> dict:
    """A statue.Cutter as plain data (dataclass fields; the holder stays a tuple of tuples)."""
    import dataclasses
    return {f.name: getattr(cutter, f.name) for f in dataclasses.fields(cutter)}


def _cutter_back(d: dict):
    return S.Cutter(**{k: (tuple(tuple(x) for x in v) if k == "holder" else v) for k, v in d.items()})


def _cutter(tool, p):
    """The step's cutter: the tool in the step's spindle, with the step's extension holder ('d,l; d,l' mm)."""
    return S.cutter_from_tool(tool, _spindle(p.get("spindle", "")), S.parse_extension(p.get("extension", "")))


def _spindle(key):
    if not key:
        return None
    from . import spindles
    return spindles.preset(str(key))


# the options a setup of the roughing chain may state, in their text order
SETUP_OPTIONS = ("floor", "stepdown", "leadin", "retract", "plane", "lift")
SETUP_LENGTHS = {"stepdown": False, "leadin": True, "retract": True, "plane": True,     # a length in mm: may it be 0?
                 "lift": True}


def floor_text(path, sha: str = "") -> str:
    """'<file>#<sha256>' of a floor file (statue.Floor.save) for a setup's `floor=` option; the hash is that of
    the file's bytes now when none is given."""
    path = str(path)
    if any(ch in path for ch in ",;#=\n"):
        raise ValueError("a floor file path cannot hold ',', ';', '#' or '=' (got '{}')".format(path))
    return "{}#{}".format(path, sha or hashlib.sha256(Path(S.expand_data_path(path)).read_bytes()).hexdigest())


def _floor_parts(spec: str):
    path, sep, sha = str(spec).strip().rpartition("#")
    sha = sha.strip().lower()
    if not sep or not path.strip() or len(sha) != 64 or any(ch not in "0123456789abcdef" for ch in sha):
        raise ValueError("a setup's floor is 'floor=<file>#<sha256 of the file>' (got '{}')".format(spec))
    return path.strip(), sha


def load_floor(spec: str):
    """The statue.Floor a setup's `floor=<file>#<sha256>` names (${LITHOCAM_DATA} allowed in the path). A file that
    is missing, or whose bytes do not give the stated hash, is an error: the floor is part of the roughing chain's
    identity, and a chain is never planned on a floor other than the one its text names."""
    path, sha = _floor_parts(spec)
    f = Path(S.expand_data_path(path))
    if not f.is_file():
        raise ValueError("the floor file of a roughing setup is missing: {}".format(f))
    got = hashlib.sha256(f.read_bytes()).hexdigest()
    if got != sha:
        raise ValueError("the floor file of a roughing setup has changed: {} (sha256 {}, the setup states {})".format(
            f, got, sha))
    return S.Floor.load(f)


def parse_setups(text) -> List[tuple]:
    """'table,tilt; table,tilt,floor=<file>#<sha256>,stepdown=<mm>,leadin=<mm>,retract=<mm>,plane=<mm>,lift=<mm>; ...'
    (deg) -> one tuple
    per setup: (table, tilt), or (table, tilt, (("floor", "<file>#<sha256>"), ("stepdown", mm), ...)) holding the
    options the setup states (SETUP_OPTIONS order). floor: a height map in the setup frame the tool tip never goes
    under (statue.Floor, statue.rough_setup); stepdown: this setup's own, in place of the step's; leadin: the
    setup's first move starts this far over its first cut along the tool axis; retract: the length of the retract
    after its last cut (both in place of the setup's safe height, never beyond it: statue.rough_setup; what moves
    the tool on from the retract's end, or to the lead-in's start, is a planned link with every check of one);
    plane: the local retract plane, this far outside everything standing (O67(a): the last retract and the lead-in
    end there unless retract or leadin is stated); lift: a link between two runs longer than this goes up to the
    plane, a shorter one stays low (needs plane). plane and lift are job data, EXAMPLE values where a job states
    them; statue.rough_setup assumes none. The tuples are plain data: the chain's cache key and the roughing record read them as they are."""
    out = []
    for s in str(text or "").replace("\n", ";").split(";"):
        if not s.strip():
            continue
        parts = [x.strip() for x in s.split(",")]
        if len(parts) < 2 or any("=" in x for x in parts[:2]) or any("=" not in x for x in parts[2:]):
            raise ValueError("a setup is 'table_deg,tilt_deg' with the options 'floor=<file>#<sha256>', "
                             "'stepdown=<mm>', 'leadin=<mm>', 'retract=<mm>', 'plane=<mm>' and 'lift=<mm>' after it "
                             "(got '{}')".format(
                                 s.strip()))
        v = [float(x) for x in parts[:2]]
        if len(parts) == 2:
            out.append((v[0], v[1]))
            continue
        d = {}
        for o in parts[2:]:
            k, val = (x.strip() for x in o.split("=", 1))
            if k not in SETUP_OPTIONS or k in d:
                raise ValueError("a setup's options are {} once each (got '{}' in '{}')".format(
                    ", ".join(SETUP_OPTIONS), k, s.strip()))
            if k == "floor":
                d[k] = "{}#{}".format(*_floor_parts(val))
            else:
                x = float(val)
                if not (math.isfinite(x) and (x > 0 or (x == 0 and SETUP_LENGTHS[k]))):
                    raise ValueError("a setup's {} is a length {} mm (got '{}')".format(
                        k, "of at least 0" if SETUP_LENGTHS[k] else "over 0", val))
                d[k] = x
        out.append((v[0], v[1], tuple((k, d[k]) for k in SETUP_OPTIONS if k in d)))
    return out


def setups_text(setups) -> str:
    """The setups text of statue.Setup objects, or of parse_setups tuples (options kept: parse_setups of the text
    gives the tuples back)."""
    out = []
    for s in setups:
        if isinstance(s, (tuple, list)):
            tb, tl, opt = float(s[0]), float(s[1]), dict(s[2]) if len(s) > 2 else {}
        else:
            tb, tl, opt = s.table_deg, s.tilt_deg, {}
        t = "{:g},{:g}".format(round(tb, 3), round(tl, 3))
        if "floor" in opt:
            t += ",floor=" + floor_text(*_floor_parts(opt["floor"]))
        for o in SETUP_LENGTHS:
            if o in opt:
                t += ",{}={!r}".format(o, float(opt[o]))
        out.append(t)
    return "; ".join(out)


def _region_mask(model, region):
    """Faces inside 'zmin,zmax' or 'xmin,ymin,zmin,xmax,ymax,zmax' (mm); empty = all."""
    if region is None or not str(region).strip():
        return None
    v = [float(x) for x in str(region).replace(";", ",").split(",") if x.strip()]
    A = model.V[model.F]
    flo, fhi = A.min(1), A.max(1)                    # faces that reach into the region (long faces are kept whole)
    if len(v) == 2:
        return (fhi[:, 2] >= v[0]) & (flo[:, 2] <= v[1])
    if len(v) == 6:
        lo, hi = np.array(v[:3]), np.array(v[3:])
        return np.all((fhi >= lo) & (flo <= hi), axis=1)
    raise ValueError("region is 'zmin,zmax' or 'xmin,ymin,zmin,xmax,ymax,zmax' (mm)")


# ---------------------------------------------------------------- the table: index sectors or E1 angles per move
def table_moves(model, cutter, passes, table="index", table_deg=0.0, sector_deg=360.0, facing_deg=180.0,
                e1_rate=1.0, e1_min=-360.0, e1_max=360.0, clearance=15.0, margin=1.0, facing_offset=0.0):
    """Moves of finishing passes for the table mode (see the module text). Returns (moves, info)."""
    passes = S.order_passes(passes)
    if not passes:
        return [], {"passes": 0}
    # the table turns the tool axis to the robot side, `facing_offset` off the robot's direction: a horizontal axis
    # aimed straight at the robot lines the forearm up with the tool and puts the wrist at its singularity
    facing_deg = float(facing_deg) + float(facing_offset)
    ang = S.table_track(passes, float(facing_deg), float(e1_rate), (float(e1_min), float(e1_max)))
    if table == "e1":
        passes, ang = S.track_split(passes, float(facing_deg), float(e1_rate), (float(e1_min), float(e1_max)))
        moves, blocked = S.passes_to_moves(model, cutter, passes, float(clearance), e1=ang, margin=margin)
        es = np.concatenate(ang)
        return moves, {"passes": len(passes), "links_blocked": blocked, "e1_min_deg": float(es.min()),
                       "e1_max_deg": float(es.max())}
    if table != "index":
        raise ValueError("table must be 'index' or 'e1' (got '{}')".format(table))
    if float(sector_deg) >= 360.0 - 1e-9:
        sel = passes
    else:
        secs = S.split_by_sector(passes, ang, float(sector_deg))
        want = float(table_deg) % 360.0
        sel = next((v for k, v in secs.items() if abs(math.remainder(k - want, 360.0)) < 1e-6), [])
        sel = S.order_passes(sel)
    moves, blocked = S.passes_to_moves(model, cutter, sel, float(clearance), margin=margin)
    return _tag(moves, table_deg), {"passes": len(sel), "links_blocked": blocked}


def _tag(moves, table_deg):
    """Moves of one table index carry its angle, so studio.program solves them with the bounded solver
    (solve_e1_moves); the angle is posted only with the table as E1."""
    return [(m[0], m[1], m[2], {"e1": float(table_deg)}) for m in moves]


def sectors_used(tris, tool, step_kind, sector_deg, **params) -> List[float]:
    """Table indices (deg) whose sector holds passes of a finishing-type step: the program needs a setup step and
    one step per index. Runs the step's planner (cached)."""
    params = _with_defaults(step_kind, params)
    passes = _passes(step_kind, tris, tool, params)
    if not passes:
        return []
    passes = S.order_passes(passes)
    ang = S.table_track(passes, float(params.get("facing_deg", 180.0)), float(params.get("e1_rate", 1.0)),
                        (float(params.get("e1_min", -360.0)), float(params.get("e1_max", 360.0))))
    secs = S.split_by_sector(passes, ang, float(sector_deg))
    return sorted(k for k, v in secs.items() if sum(len(p.tips) for p in v) >= 3)


# Indexed finishing from N table positions (2026-11-21, planner4 item 4; off unless a program is built with it).
# The passes of a finishing-type step are made once; each point goes to the table position (of N = 360 / sector)
# nearest the angle that turns its tool axis to the robot (statue.split_by_sector), and one step per used position
# cuts its share with the table standing still. The link planner then works with a fixed table: six coordinates,
# the arm-only continuous check. What it costs: every pass that crosses a sector border is cut there (a retract and
# a re-entry in the cut surface, counted by sector_report), and inside a sector the tool axis is up to half a sector
# (plus the 5 deg hysteresis) off the facing direction. The step between two sectors' cuts depends on the table's
# indexing accuracy, which is the cell owner's number; nothing here assumes one.
def sector_report(tris, tool, step_kind, sector_deg, **params) -> dict:
    """What indexing a finishing-type step at `sector_deg` does to its passes: the used table positions, the
    passes before, the pieces after, the cuts at sector borders (seams: pieces minus the passes that kept a piece),
    the points lost in pieces under two points, and the points per position. Runs the step's planner (cached)."""
    params = _with_defaults(step_kind, params)
    passes = S.order_passes(_passes(step_kind, tris, tool, params))
    if not passes:
        return {"sectors": [], "passes": 0, "pieces": 0, "seams": 0, "points": 0, "points_lost": 0}
    ang = S.table_track(passes, float(params.get("facing_deg", 180.0)) + float(params.get("facing_offset", 0.0) or 0.0),
                        float(params.get("e1_rate", 1.0)),
                        (float(params.get("e1_min", -360.0)), float(params.get("e1_max", 360.0))))
    n_pts = int(sum(len(q.tips) for q in passes))
    kept, pieces, per = 0, 0, {}
    for q, e in zip(passes, ang):
        one = S.split_by_sector([q], [e], float(sector_deg))
        k = sum(len(v) for v in one.values())
        pieces += k
        kept += 1 if k else 0
        for a, v in one.items():
            per[a] = per.get(a, 0) + int(sum(len(x.tips) for x in v))
    return {"sectors": sorted(per), "passes": len(passes), "pieces": int(pieces), "seams": int(pieces - kept),
            "points": n_pts, "points_lost": int(n_pts - sum(per.values())),
            "points_per_sector": {"{:g}".format(a): per[a] for a in sorted(per)}}


def indexed_steps(kind, params, tris, tool, n: int, label: str = "", home=None, home_speed: float = 50.0) -> List[dict]:
    """The steps of one finishing-type step run from `n` table positions: per used position a setup (yaw = the
    position), the step with table "index", table_deg and sector_deg = 360 / n, and between two positions a joint
    move to `home` (a joints text as a movej step takes it; None = no move). `params`: the step's parameters
    without "tool" handling changed (the tool id stays in them). Returns step dicts {"kind", "params", "label"}."""
    n = int(n)
    if n < 1:
        raise ValueError("indexed finishing needs at least one table position (got {})".format(n))
    sector = 360.0 / n
    plan_p = {k: v for k, v in params.items() if k not in ("tool", "table", "table_deg", "sector_deg")}
    used = sectors_used(tris, tool, kind, sector, **plan_p)
    out = []
    for j, a in enumerate(used):
        if j and home is not None:
            out.append({"kind": "movej", "params": {"joints": home, "speed": float(home_speed)}, "label": "Home"})
        out.append({"kind": "setup", "params": {"stock_margin": 0.0, "yaw": float(a), "tilt": 0.0},
                    "label": "Table index {:g} deg".format(a)})
        out.append({"kind": kind, "params": dict(params, table="index", table_deg=float(a), sector_deg=sector),
                    "label": "{} (index {:g} deg of {})".format(label or kind, a, n)})
    return out


def indexed_program(steps, tris, tools, n: int, kinds=("statue_finish5",)) -> List[dict]:
    """A program's steps with every step of `kinds` that runs the table as E1 replaced by indexed_steps at `n`
    table positions; n = 0 returns the steps unchanged (as dicts). `steps`: objects or dicts with kind, params,
    label; `tools`: {id: tool}. The home between two positions is the joint move that follows the step in the
    program (if one does). When the program goes on with another kind of cutting step, the setup it had before
    the indexed group is repeated in front of that step (the group left the table at its last position)."""
    def as_dict(st):
        if isinstance(st, dict):
            return {"kind": st["kind"], "params": dict(st.get("params", {})), "label": st.get("label", "")}
        return {"kind": st.kind, "params": dict(st.params), "label": st.label}
    src = [as_dict(st) for st in steps]
    if not n:
        return src
    out = []
    yaw = None                    # the setup the program had before an indexed group
    restore = False               # an indexed group moved the table: the next other cutting step needs its setup
    for k, st in enumerate(src):
        if st["kind"] == "setup":
            yaw, restore = st, False
        if st["kind"] in kinds and str(st["params"].get("table", "index")) == "e1":
            nxt = src[k + 1] if k + 1 < len(src) else None
            home = nxt["params"].get("joints") if nxt is not None and nxt["kind"] == "movej" else None
            tool = tools[st["params"]["tool"]]
            grp = indexed_steps(st["kind"], st["params"], tris, tool, n, st["label"].split(" (table as E1)")[0], home)
            out += grp
            restore = restore or bool(grp)
            continue
        if restore and yaw is not None and st["kind"] not in ("movej", "comment", "setup", "set_tool"):
            out.append({"kind": "setup", "params": dict(yaw["params"]), "label": yaw["label"]})
            restore = False
        out.append(st)
    return out


# ---------------------------------------------------------------- roughing
# The chain shared between processes (2026-12-04). Every worker that plans or checks a roughing step needs the whole
# chain (statue_rough, rough_stone, the stone guard, the closure), and each computed it again: on the statue Rough
# program about 35 s per process, slower as more workers run at once. The chain is kept as a plan file (_shared)
# like the pass plans, written with pickle (the chain holds RoughResult, SdfStock, SweptBoxes and the move tuples:
# every field is kept as it is, arrays bit for bit) and read with _ChainUnpickler, which builds lithocam's own classes
# and numpy arrays only. The file key: the in-process key (_rough_key: part digest, stock, setups with their floor
# hashes, every step value, the cutter as rough_setup gets it, the blank's path and stamp), the blank's bytes
# (sha256) and the code (_chain_stamp: every .py file of the lithocam package, numpy's version, the core module).
class _ChainUnpickler(pickle.Unpickler):
    """Only what a roughing chain holds: lithocam's own classes and numpy's array and scalar rebuild. Any other name
    (a function, another module) is refused, so a file in the plan folder cannot run code; _shared then computes."""
    _NP = {("numpy", "dtype"), ("numpy", "ndarray"), ("numpy._core.numeric", "_frombuffer"),
           ("numpy.core.numeric", "_frombuffer"), ("numpy._core.multiarray", "_reconstruct"),
           ("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "scalar"),
           ("numpy.core.multiarray", "scalar")}

    def find_class(self, module, name):
        if (module, name) in self._NP:
            return super().find_class(module, name)
        if module.startswith("lithocam.") and "." not in name:
            obj = super().find_class(module, name)
            if isinstance(obj, type):
                return obj
        raise pickle.UnpicklingError("a roughing chain file names {}.{}: refused".format(module, name))


def _chain_stamp() -> str:
    """The code a roughing chain depends on: _code_stamp, every .py file of the lithocam package and numpy's version.
    A change of any of them makes every stored chain unreachable."""
    if "chain_stamp" not in _plan_state:
        h = hashlib.sha1(_code_stamp().encode())
        root = Path(S.__file__).parent
        for f in sorted(root.rglob("*.py")):
            h.update(f.relative_to(root).as_posix().encode())
            h.update(f.read_bytes())
        h.update(np.__version__.encode())
        _plan_state["chain_stamp"] = h.hexdigest()
    return _plan_state["chain_stamp"]


def _blank_path(blank) -> str:
    return S.expand_data_path(str(blank)) if blank else ""


def file_sha256(path) -> str:
    """SHA-256 of a file's bytes: what a cache or reuse key holds for a file a plan reads (a file rewritten in place,
    even with its size and time kept, is another key). "" without a path, "unreadable" when it cannot be read."""
    if not path:
        return ""
    h = hashlib.sha256()
    try:
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 22), b""):      # 4 MB at a time (a scan file may be large)
                h.update(chunk)
    except OSError:
        return "unreadable"
    return h.hexdigest()


def blank_sha256(blank) -> str:
    """file_sha256 of a roughing step's blank STL (its `blank` parameter as written; "" without one)."""
    return file_sha256(_blank_path(blank)) if blank else ""


def _rough_key(mk, tool, cutter, stock, setups, stepdown, stepover, allowance, cell, spindle, table_radius,
               table_height, clearance, stock_cell, facing_deg, blank="") -> str:
    """The in-process key of a roughing chain: every input of _rough_chain's run (the cutter as rough_setup gets it:
    tool and spindle; the tool's diameter for the default stock cell; the blank's path and bytes)."""
    return _key("rough", mk, stock, setups, stepdown, stepover, allowance, cell, spindle, table_radius, table_height,
                clearance, stock_cell, facing_deg, getattr(tool, "id", ""), float(tool.diameter), str(blank or ""),
                dataclasses.asdict(cutter), blank_sha256(blank))


def _rough_file_key(k: str, blank="") -> str:
    """The plan-file key of the chain of in-process key k: k, the blank's bytes and the code (_chain_stamp)."""
    return _key("rough-chain", k, blank_sha256(blank), _chain_stamp())


def _dump_chain(ch) -> dict:
    return {"chain": np.frombuffer(pickle.dumps(ch, protocol=5), np.uint8)}


def _load_chain(z: dict):
    return _ChainUnpickler(io.BytesIO(z["chain"].tobytes())).load()


def _rough_chain(tris, tool, stock, setups, stepdown, stepover, allowance, cell, spindle, table_radius,
                 table_height, clearance, stock_cell, facing_deg, blank=""):
    mk, (V, F) = _mesh(tris)
    cutter = S.cutter_from_tool(tool, _spindle(spindle))
    k = _rough_key(mk, tool, cutter, stock, setups, stepdown, stepover, allowance, cell, spindle, table_radius,
                   table_height, clearance, stock_cell, facing_deg, blank)
    # the floors the setups name (their file and hash are in `setups`, so in the key above): read and checked on
    # every call, also when the chain is in the cache, so a missing or changed file is an error at once
    floors = {j: load_floor(dict(su[2])["floor"]) for j, su in enumerate(setups)
              if len(su) > 2 and "floor" in dict(su[2])}

    def run():
        sc = float(stock_cell) if stock_cell and stock_cell > 0 else max(2.0, float(tool.diameter) / 4)
        if blank:                     # the blank the wire cuts left (a closed mesh, mm, part frame)
            Vb, Fb = S.weld(cam.load_stl(S.expand_data_path(str(blank))))
            st = SdfStock.from_mesh(Vb, Fb, sc)
        else:
            st = SdfStock.from_box([stock["xmin"], stock["ymin"], stock["zmin"]],
                                   [stock["xmax"], stock["ymax"], stock["zmax"]], sc)
        v0 = st.volume()
        obst = [S.table_mesh(float(table_radius), float(table_height))] if table_radius and table_radius > 0 else []
        q = S.MeshQuery(V, F, max(float(cell or sc), 1.0) * 2)
        fld = S.mesh_field(V, F, sc, cutter.radius + cutter.flute + 4 * sc)
        out = []
        undo = []                     # per setup: the stock nodes it changed and their values before it
        for j, s_ in enumerate(setups):
            tb, tl = float(s_[0]), float(s_[1])
            opt = dict(s_[2]) if len(s_) > 2 else {}
            ax = S.facing_axis(tb, tl, float(facing_deg))
            su = S.Setup(tb, tl, ax, S.frame_z(ax))
            was = st.sdf.copy()
            out.append(S.rough_setup(V, F, su, st, cutter, float(opt.get("stepdown", stepdown)), float(stepover),
                                     float(allowance), float(clearance), float(cell or sc), obst, q, part_field=fld,
                                     floor=floors.get(j), leadin=opt.get("leadin"), retract=opt.get("retract"),
                                     plane=opt.get("plane"), lift=opt.get("lift")))
            ch_ = np.flatnonzero(was.ravel() != st.sdf.ravel())
            undo.append((ch_, was.ravel()[ch_].copy()))
        part_occ = S.occupancy(V, F, st.origin, st.cell, st.shape)
        left = (st.sdf < 0) & ~part_occ
        return {"results": out, "stock_before_mm3": v0, "stock_after_mm3": st.volume(),
                "leftover_outside_part_mm3": float(left.sum()) * st.cell ** 3,
                "part_mm3": float(part_occ.sum()) * st.cell ** 3, "stock": st, "undo": undo, "key": k}
    return _cached(k, lambda: _shared(_rough_file_key(k, blank), run, _dump_chain, _load_chain))


def statue_rough(tris, mesh, tool, stock, setups="", index=0, stepdown=10.0, stepover=8.0, allowance=2.0, cell=0.0,
                 facing_deg=180.0, spindle="", table_radius=0.0, table_height=40.0, clearance=20.0, stock_cell=0.0,
                 blank="", facing_offset=0.0, **_):
    """Z-level roughing of setup `index` of `setups` ('table,tilt; ...' deg, the roughing order) on the stock left by
    the setups before it (statue.rough_setup), starting from `blank` (an STL of the stock after the diamond-wire cuts;
    ${LITHOCAM_DATA} allowed) or else the station's stock box. The tool axis is the setup's axis, so the step needs
    the table turned to the setup's table angle first (a setup step with that yaw)."""
    su = parse_setups(setups)
    if not su:
        raise ValueError("statue_rough needs setups 'table,tilt; ...' (statue.plan_setups gives them)")
    if not 0 <= int(index) < len(su):
        raise ValueError("index {} is outside 0..{}".format(index, len(su) - 1))
    t0 = time.perf_counter()
    ch = _rough_chain(tris, tool, stock, su, stepdown, stepover, allowance, cell, spindle, table_radius, table_height,
                      clearance, stock_cell, facing_deg, blank)
    r = ch["results"][int(index)]
    REPORTS["statue_rough[{}]".format(int(index))] = dict(r.report(), leftover_after_all_setups_dm3=round(
        ch["leftover_outside_part_mm3"] / 1e6, 3), stock_dm3=round(ch["stock_before_mm3"] / 1e6, 3),
        part_dm3=round(ch["part_mm3"] / 1e6, 3), plan_s=round(time.perf_counter() - t0, 1))
    _LAST_STEP["key"] = "statue_rough[{}]".format(int(index))
    # no chord check and no cutter guard for roughing: clear what an earlier finishing step left, so this step's
    # planning never checks its moves against another step's part model and cutter
    _LAST_STEP["chord"] = None
    _LAST_STEP["guard"] = None
    return _tag(r.moves, su[int(index)][0] + float(facing_offset or 0.0))   # the setup step turns the table there


# ---------------------------------------------------------------- the stone at a roughing step's two ends
# O61 (planner round 11, 2026-11-29). Until now the moves into and out of a roughing step were checked against the
# cell only (the finished part, the table): a short retract followed by a joint move through the pocket would have
# been posted. The stone present at the step's two ends is the chain's own stock, exact in time: before the setup's
# first cut it is the stock the setups before it leave (nothing else cuts in between), after its last cut the stock
# it leaves. Both count every cut the chain generates for those setups as made: a cut left out leaves more stone
# than this model holds (the roughing record counts it; a record that is not clean refuses every finishing step).
# What is checked against it (RoughStoneGuard): the rigid tool bodies and the robot's links as studio.stock_guard
# checks them for the finishing steps (the station's body clearances against "stock"), and the cutting part: the
# cylinder of the tool radius over the flute length, covered by a lattice of balls, which keeps the station's
# rough_cutter_clearance from the modelled stone (cutter_clearance; O61 clearance, 2026-11-30: a value from job data,
# never from code; not set = 0 mm, contact only, with a warning, as an unset body clearance; the model counts a node
# within half a cell diagonal of the stone as stone).
# Where (studio.program): the first sample of the step when it is not a cut (the lead-in's start; stone before) and
# the last when it is not a cut (the retract's end; stone after), every body; the robot's links on the motion from
# the first sample to the first cut and from the last cut to the last sample; the joint move into the step (stone
# before) and every joint or linear move after it up to the next other step (stone after), with the links planned
# for them. NOT checked against the stone: the tool bodies on the straight lead-in and retract between those two
# samples and the cut (they stand in the column the cuts leave: the holder and shank rule of statue.rough_setup; the
# voxel model cannot show that column clear, its stone reaches half a cell diagonal past every stone node), and the
# links between cuts inside the setup (the stone changes with every cut there; statue.rough_setup's link rule reads
# its height map at the start of each level).
ROUGH_STONE_KEY = "_rough_stone"     # step parameter: a roughing step whose ends are checked (program, parallel)
ROUGH_MODELS_KEPT = 3                # stone models kept per process (each a padded grid of the whole stock)
_ROUGH_MODELS: Dict[tuple, object] = {}


def rough_stock_at(ch: dict, j: int) -> np.ndarray:
    """The stock values of a roughing chain (_rough_chain) before its setup j (0 .. number of setups; the number of
    setups = after the last), as a new array: the chain's final stock with the changes of setups j .. last undone."""
    sdf = np.array(ch["stock"].sdf, dtype=np.float32, copy=True)
    flat = sdf.reshape(-1)
    for idx, old in reversed(ch["undo"][int(j):]):
        flat[idx] = old
    return sdf


def rough_stone(tris, tool, stock, when: str, setups="", index=0, stepdown=10.0, stepover=8.0, allowance=2.0,
                cell=0.0, facing_deg=180.0, spindle="", table_radius=0.0, table_height=40.0, clearance=20.0,
                stock_cell=0.0, blank="", **_):
    """The stone present (studio.stock_guard.StockModel; voxels only, the part is stone in it) before ("before") or
    after ("after") setup `index` of the chain that statue_rough plans with the same arguments."""
    if when not in ("before", "after"):
        raise ValueError("when is 'before' or 'after' (got {!r})".format(when))
    su = parse_setups(setups)
    ch = _rough_chain(tris, tool, stock, su, stepdown, stepover, allowance, cell, spindle, table_radius, table_height,
                      clearance, stock_cell, facing_deg, blank)
    j = int(index) + (1 if when == "after" else 0)
    key = (ch["key"], j)
    if key not in _ROUGH_MODELS:
        st = ch["stock"]
        m = _stock_guard.StockModel(rough_stock_at(ch, j), st.origin, st.cell, st.band,
                                    "the stock {} roughing setup {} of {}".format(when, int(index) + 1, len(su)))
        while len(_ROUGH_MODELS) >= ROUGH_MODELS_KEPT:
            _ROUGH_MODELS.pop(next(iter(_ROUGH_MODELS)))
        _ROUGH_MODELS[key] = m
    return _ROUGH_MODELS[key]


class RoughStoneGuard(_stock_guard.StockGuard):
    """studio.stock_guard.StockGuard with the cutting part checked too (section text). The cutting part is the
    cylinder of radius r over t = 0 .. flute from the tip, covered by balls: squares of side CUT_LATTICE_MM that meet
    the tool's disc, in slices of at most CUT_LATTICE_MM along the axis; the ball about the centre of a square's slice
    holds its box (cover radius sqrt(a^2 / 2 + dt^2 / 4)). A flat bottom is read at the tip, not a tool radius under
    it as a chain of balls on the axis reads it. The cylinder is round about the axis, so the lattice's turn about the
    axis does not matter; between two checked samples of a motion a point of it moves at most SWEPT_MM + (t + r)
    SWEPT_DEG (rad), and its balls grow by half of that, as the bodies' balls do."""

    CUT_LATTICE_MM = 4.0      # lattice spacing (a resolution, not a physical value: the cover radius is added)

    def __init__(self, inner, robot, work, F, yaw0: float, model, stack, clearance, arm_caps, radius: float,
                 flute: float, cut_clearance: float, arm_mesh=None):
        super().__init__(inner, robot, work, F, yaw0, model, stack, clearance, arm_caps, arm_mesh)
        r, fl, a = float(radius), float(flute), float(self.CUT_LATTICE_MM)
        if not (r > 0 and fl > 0):
            raise ValueError("the cutting part needs a radius and a flute length over 0 (got {}, {})".format(r, fl))
        cc = float(cut_clearance)
        if not (cc >= 0 and math.isfinite(cc)):
            raise ValueError("the cutting part's clearance is {} mm (must be 0 or more)".format(cc))
        self.cut_clearance = cc           # mm the cutting part keeps from the stone (station rough_cutter_clearance)
        n = int(math.ceil(r / a))
        c = (np.arange(-n, n) + 0.5) * a
        X, Y = np.meshgrid(c, c, indexing="ij")
        keep = np.hypot(np.clip(0.0, X - a / 2, X + a / 2), np.clip(0.0, Y - a / 2, Y + a / 2)) <= r
        ns = max(int(math.ceil(fl / a - 1e-9)), 1)
        dt = fl / ns
        tc = (np.arange(ns) + 0.5) * dt
        xy = np.c_[X[keep], Y[keep]]
        self._cut = np.c_[np.tile(xy, (ns, 1)), np.repeat(tc, len(xy))]          # (m, 3): x, y, t
        self._cut_cover = math.sqrt(a * a / 2.0 + dt * dt / 4.0)
        self._cut_reach = np.repeat(tc + dt / 2.0, len(xy)) + r                   # a bound of t + r per ball
        self.cut_radius, self.cut_flute = r, fl

    def cutter_margins(self, tips, axes) -> np.ndarray:
        """Per pose (tips mm, tool axes from the tip towards the flange, part frame): the least lower bound of the
        distance from the cutting part to the stone less the cutting part's clearance (mm); under 0 or NaN: not known
        to keep the clearance."""
        tips = np.atleast_2d(np.asarray(tips, float))
        A = np.atleast_2d(np.asarray(axes, float))
        A = A / np.linalg.norm(A, axis=1, keepdims=True)
        ref = np.where(np.abs(A[:, :1]) < 0.9, np.array([[1.0, 0.0, 0.0]]), np.array([[0.0, 1.0, 0.0]]))
        U = np.cross(A, ref)
        U /= np.linalg.norm(U, axis=1, keepdims=True)
        W = np.cross(A, U)
        grow = 0.5 * (self.SWEPT_MM + self._cut_reach * math.radians(self.SWEPT_DEG)) * self._pad
        need = self._cut_cover + grow + self.cut_clearance
        x, y, t = self._cut[:, 0], self._cut[:, 1], self._cut[:, 2]
        out = np.empty(len(tips))
        for s in range(0, len(tips), 2000):
            e = s + 2000
            P = (tips[s:e, None, :] + A[s:e, None, :] * t[None, :, None] + U[s:e, None, :] * x[None, :, None] +
                 W[s:e, None, :] * y[None, :, None])
            d = self.model.lower_bound(P) - need[None, :]
            out[s:e] = np.min(np.where(np.isnan(d), -np.inf, d), axis=1)
        return out

    def _hits_at(self, tips, axes) -> np.ndarray:
        bad = super()._hits_at(tips, axes)
        rest = np.nonzero(~bad)[0]
        if len(rest):
            hit = ~(self.cutter_margins(np.atleast_2d(tips)[rest], np.atleast_2d(axes)[rest]) >= 0)
            bad[rest] = hit
            self.hit_count += int(hit.sum())
        return bad


def cutter_clearance(station) -> Tuple[float, str]:
    """(mm, note) the cutting part keeps from the stone on a roughing step's non-cutting moves, from the station's
    rough_cutter_clearance: a number of mm, or {"mm": number, "note": text}. Not set (None): (0.0, "") and the caller
    warns (contact only, as before the field existed). Anything else raises ValueError: nothing is assumed."""
    v = getattr(station, "rough_cutter_clearance", None)
    if v is None:
        return 0.0, ""
    note = ""
    if isinstance(v, dict):
        if set(v) - {"mm", "note"} or "mm" not in v:
            raise ValueError('rough_cutter_clearance: a number of mm or {{"mm": number, "note": text}} (got keys '
                             '{})'.format(", ".join(sorted(map(str, v))) or "none"))
        note, v = str(v.get("note") or ""), v["mm"]
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating)):
        raise ValueError("rough_cutter_clearance: {!r} is not a number of mm".format(v))
    mm = float(v)
    if not (mm >= 0 and math.isfinite(mm)):
        raise ValueError("rough_cutter_clearance: {} mm (must be 0 or more)".format(mm))
    return mm, note


def rough_guards(backend, robot, work, F, yaw0: float, station, part, tool, p: dict):
    """(guard before, guard after, why): RoughStoneGuard around `backend` with the stone present before and after the
    roughing setup of the step parameters `p` (section text), or (None, None, the reason it cannot be checked)."""
    if backend is None or not getattr(backend, "checks_collision", False):
        return None, None, "the cell checks no collision"
    if part is None or station is None or getattr(station, "stock", None) is None or tool is None:
        return None, None, "no part, stock or tool"
    if not np.allclose(np.asarray(F, float), np.eye(4)):
        return None, None, "a tilted setup frame (the chain is planned in the part frame)"
    cc, cc_note = cutter_clearance(station)          # a bad value raises: the step is refused, nothing is assumed
    from . import cell_limits, spindles
    tris = part[0] if isinstance(part, (tuple, list)) else part
    gp = {k: v for k, v in p.items() if k not in ("tool", ROUGH_STONE_KEY, _stock_guard.REF_KEY)}
    rest = REST_KEY in gp                             # a rest roughing step: the rest chain's stone (rest_rough)
    if rest:
        mb, ma = rest_models(tris, tool, station.stock, gp)
    else:
        mb = rough_stone(tris, tool, station.stock, "before", **gp)
        ma = rough_stone(tris, tool, station.stock, "after", **gp)
    table, _ = _stock_guard.apply_clearance(backend, station, 0.0)
    st = backend.cutter_state() if hasattr(backend, "cutter_state") else None
    body = None
    if st is not None and not st[3]:
        body = spindles.collision_cutter(tool, spindles.stickout(tool), st[1], list(st[2]))
    stack = _stock_guard.tool_stack(getattr(backend, "spindle", None), body, robot.tcp_offset)
    if stack is None:
        return None, None, "a tool body is not coaxial with the tool axis"
    need = {c: table[(c, "stock")] for c in cell_limits.BODY_CLASSES}
    cl = _stock_guard._cell_of(backend)
    caps = (_stock_guard.arm_capsules(cl, robot) if cl is not None else None) or None
    mesh = _stock_guard.arm_meshes(cl, robot) if caps else None      # the real link meshes decide (O61)
    cutter = S.cutter_from_tool(tool, _spindle(p.get("spindle", "")))
    # the stone the cuts beyond the tool's reach would remove stays (reach_chain, 2026-12-02): in this setup and in
    # every one after the setup that left it
    rr = None if rest else reach_chain(tris, tool, station.stock, gp, stack, need, cutter.radius, cutter.flute)
    if rr is not None:
        mb, ma = rr["before"], rr["after"]
    out = [RoughStoneGuard(backend, robot, work, F, yaw0, m, stack, need, caps, cutter.radius, cutter.flute, cc,
                           mesh) for m in (mb, ma)]
    why = [] if caps else ["the robot's links have no capsule cover (not checked against the stone)"]
    if getattr(station, "rough_cutter_clearance", None) is None:
        why.append("WARNING: the station sets no rough_cutter_clearance: the cutting part keeps 0 mm from the stone "
                   "(contact only)")
    else:
        why.append("cutting part clearance {:g} mm{}".format(cc, " ({})".format(cc_note) if cc_note else ""))
    return out[0], out[1], "; ".join(why)


# ---------------------------------------------------------------- reach-aware roughing depth (owner, 2026-12-02)
# A roughing cut sample whose rigid tool bodies (shank, holder, spindle: the stack and body clearances the O71 check
# reads, rough_end_check) are under their clearance from the stone after the setup is not planned: the tool cannot
# reach that deep from this setup's axis, and no spin, posture or table angle changes that (the bodies are coaxial
# with the tool axis). Such a sample is "beyond_tool_reach" (studio.causes): left out of the step's moves before the
# ladder, its stone kept in the stone model (the stone its cut moves would remove: no credit), so it is held for a
# later stage (rest machining). Keeping stone adds stone after the setup, which can put more samples under the
# clearance: the check runs again on the samples left until no sample is added (a fixed point: the stone only grows
# and the samples are finite). The kept stone stays in the stone before and after every later setup of the chain
# (their cuts were generated on the stock without it, so none of them removes it). The check is the O71 check of
# the bodies, with REACH_EPS_MM more (never less): a pose solved by the ladder sits on the move within the IK
# tolerance. The robot's links are not read here (the arm check of O71 is unchanged).
REACH_EPS_MM = 0.01            # a kept sample has every body at least this over its clearance (move poses, not IK)
REACH_ROUNDS_MAX = 200         # fixed point: rounds at most (each adds a sample at least; more = an error)
_REACH: Dict[tuple, dict] = {}
REACH_KEPT = 4


def _chain_of(tris, tool, stock, gp: dict):
    """The roughing chain (_rough_chain) of the statue_rough step parameters gp, and its setups."""
    keys = ("setups", "stepdown", "stepover", "allowance", "cell", "spindle", "table_radius", "table_height",
            "clearance", "stock_cell", "facing_deg", "blank")
    d = dict(setups="", stepdown=10.0, stepover=8.0, allowance=2.0, cell=0.0, facing_deg=180.0, spindle="",
             table_radius=0.0, table_height=40.0, clearance=20.0, stock_cell=0.0, blank="")
    d.update({k: gp[k] for k in keys if k in gp})
    su = parse_setups(d["setups"])
    return _rough_chain(tris, tool, stock, su, d["stepdown"], d["stepover"], d["allowance"], d["cell"], d["spindle"],
                        d["table_radius"], d["table_height"], d["clearance"], d["stock_cell"], d["facing_deg"],
                        d["blank"]), su


def _mark_cylinders(hit, origin, cell: float, P, a, r: float, t0: float, t1: float) -> None:
    """Mark in `hit` (bool grid, node k at origin + k cell) the nodes within r of the axis segment t0..t1 along the
    unit axis `a` from each point of P."""
    shape = np.array(hit.shape)
    a = np.asarray(a, float)
    for q in np.atleast_2d(P):
        e0, e1 = q + a * t0, q + a * t1
        lo_ = np.maximum(np.floor((np.minimum(e0, e1) - r - origin) / cell).astype(int), 0)
        hi_ = np.minimum(np.ceil((np.maximum(e0, e1) + r - origin) / cell).astype(int) + 1, shape)
        if np.any(hi_ <= lo_):
            continue
        X, Y, Z = np.meshgrid(*[np.arange(lo_[d], hi_[d]) for d in range(3)], indexing="ij")
        D = np.stack([X, Y, Z], -1) * cell + origin - q
        t = np.clip(D @ a, t0, t1)
        sub = hit[lo_[0]:hi_[0], lo_[1]:hi_[1], lo_[2]:hi_[2]]
        sub |= np.linalg.norm(D - t[..., None] * a, axis=-1) <= r


def reach_region(shape, origin, cell: float, moves, drop, radius: float, flute: float) -> np.ndarray:
    """The nodes the cut moves into and out of the dropped cut samples `drop` (indexes into moves) may sweep: within
    radius + cell of the cutting part (tip .. flute along the axis, one cell more at both ends) at points of each
    such move at most half a cell apart. A cover (more nodes than the cut removes, never fewer)."""
    hit = np.zeros(tuple(int(v) for v in shape), bool)
    n = len(moves)
    for k in sorted(set(int(v) for v in drop)):
        a = np.asarray(moves[k][2], float)
        a = a / np.linalg.norm(a)
        segs = [k - 1] if k > 0 else []
        if k + 1 < n and moves[k + 1][0] in CUT_KINDS:
            segs.append(k)
        pk = np.asarray(moves[k][1], float)
        pts = [pk[None]]
        for s in segs:
            p0, p1 = np.asarray(moves[s][1], float), np.asarray(moves[s + 1][1], float)
            ns = max(int(math.ceil(float(np.linalg.norm(p1 - p0)) / (0.5 * cell))), 1)
            pts.append(p0 + np.linspace(0.0, 1.0, ns + 1)[:, None] * (p1 - p0))
        _mark_cylinders(hit, np.asarray(origin, float), float(cell), np.unique(np.concatenate(pts), axis=0), a,
                        float(radius) + float(cell), -float(cell), float(flute) + float(cell))
    return hit


def _stone_model(sdf, st, source: str):
    return _stock_guard.StockModel(sdf, st.origin, st.cell, st.band, source)


def _reach_setup(moves, sdf_b, sdf_a, st, stack, need, radius, flute, label) -> dict:
    """The fixed point of one setup (section text). sdf_b, sdf_a: the stock values before and after the setup with
    the stone kept by the setups before it. Returns {"drop": sorted indexes, "kept": bool grid, "model": the stone
    after the setup with the kept stone, "rounds", "rows": [[index, body name, body class, margin mm], ...]}."""
    h = st.cell * math.sqrt(3.0) / 2
    cut = np.array([k for k, m in enumerate(moves) if m[0] in CUT_KINDS], int)
    sdf_a = np.array(sdf_a, np.float32, copy=True)
    gone = (sdf_b < h) & ~(sdf_a < h)                # the stone this setup's generated cuts remove
    model = _stone_model(sdf_a, st, label)
    drop = np.zeros(len(moves), bool)
    kept = np.zeros(sdf_a.shape, bool)
    rows: Dict[int, list] = {}
    rounds = 0
    tips = np.array([np.asarray(moves[k][1], float)[:3] for k in cut]).reshape(-1, 3)
    axes = np.array([np.asarray(moves[k][2], float)[:3] for k in cut]).reshape(-1, 3)
    if len(axes):
        axes = axes / np.linalg.norm(axes, axis=1, keepdims=True)
    while len(cut):
        g = _stock_guard.StockGuard(None, None, np.eye(4), np.eye(4), 0.0, model, stack, need)
        live = np.nonzero(~drop[cut])[0]
        if not len(live):
            break
        m, b = g.body_margins(tips[live], axes[live])
        new = live[~(m >= REACH_EPS_MM)]
        if not len(new):
            break
        rounds += 1
        if rounds > REACH_ROUNDS_MAX:
            raise RuntimeError("{}: the reach check found no fixed point in {} rounds".format(label, REACH_ROUNDS_MAX))
        for j, mm, bb in zip(live, m, b):
            if not (mm >= REACH_EPS_MM):
                nm, cls = (stack[int(bb)][0], stack[int(bb)][1]) if 0 <= int(bb) < len(stack) else ("", "spindle")
                rows[int(cut[j])] = [int(cut[j]), str(nm), str(cls), _num_or_none(mm)]
        drop[cut[new]] = True
        reg = reach_region(sdf_a.shape, st.origin, st.cell, moves, cut[new], radius, flute)
        add = gone & reg & ~kept
        if add.any():
            kept |= add
            sdf_a[add] = np.minimum(sdf_a[add], 0.0)
            model = _stone_model(sdf_a, st, label)
    return {"drop": [int(k) for k in np.nonzero(drop)[0]], "kept": kept, "model": model, "rounds": rounds,
            "rows": [rows[k] for k in sorted(rows)]}


def _reach_base(ch, stack, need: dict, radius: float, flute: float) -> tuple:
    return (ch["key"], tuple(tuple(s) for s in stack), tuple(sorted((str(k), float(v)) for k, v in need.items())),
            round(float(radius), 6), round(float(flute), 6), REACH_EPS_MM)


def reach_chain(tris, tool, stock, gp: dict, stack, need: dict, radius: float, flute: float) -> Optional[dict]:
    """The reach check (section text) of setup gp["index"] of the chain, with the stone kept by it and by every setup
    before it. Returns None when no setup up to it drops a sample (the chain's own models stand), else {"before",
    "after": StockModel, "drop": indexes into the setup's moves, "rows", "rounds", "stone_left_mm3" (this setup's
    kept nodes, one cell cube each), "setup"}."""
    ch, su = _chain_of(tris, tool, stock, gp)
    j = int(gp.get("index", 0) or 0)
    if not su or not 0 <= j < len(su):
        return None
    base = _reach_base(ch, stack, need, radius, flute)
    if base not in _REACH:
        while len(_REACH) >= REACH_KEPT:
            _REACH.pop(next(iter(_REACH)))
        _REACH[base] = {"setups": [], "K": np.zeros(ch["stock"].sdf.shape, bool), "out": {}}
    c = _REACH[base]
    if j in c["out"]:
        return c["out"][j]
    st = ch["stock"]
    lab = "the stock {} roughing setup {} of {} (with the stone beyond the tool's reach)"
    while len(c["setups"]) <= j:                     # the setups in order: each keeps the stone of those before it
        i = len(c["setups"])
        sb, sa = rough_stock_at(ch, i), rough_stock_at(ch, i + 1)
        K = c["K"]
        sb[K] = np.minimum(sb[K], 0.0)
        sa[K] = np.minimum(sa[K], 0.0)
        mv_i, lab_i = ch["results"][i].moves, lab.format("after", i + 1, len(su))
        from . import reuse as _reuse
        # the fixed point is a function of its arguments alone (the stone before and after the setup with the stone
        # kept so far, the moves, the bodies): through the reuse store when it is on (its model is not read here)
        r = _reuse.stage("reach_setup", lambda: _reuse.stage_key(
            "reach_setup", None, [], [sb, sa, np.asarray(st.origin, float), float(st.cell), float(st.band),
                                      [list(s) for s in stack], sorted((str(k), float(v)) for k, v in need.items()),
                                      float(radius), float(flute), lab_i, REACH_EPS_MM, REACH_ROUNDS_MAX],
            moves=mv_i), lambda: {k: v for k, v in _reach_setup(mv_i, sb, sa, st, stack, need, radius, flute,
                                                                lab_i).items() if k != "model"})
        c["setups"].append({"K_before": K.copy(), "kept": r["kept"], "drop": r["drop"], "rows": r["rows"],
                            "rounds": r["rounds"]})
        c["K"] = K | r["kept"]
    s_ = c["setups"][j]
    if not s_["K_before"].any() and not s_["drop"]:
        out = None                                  # nothing kept up to here: the chain's own models stand
    else:
        sb, sa = rough_stock_at(ch, j), rough_stock_at(ch, j + 1)
        Ka = s_["K_before"] | s_["kept"]
        sb[s_["K_before"]] = np.minimum(sb[s_["K_before"]], 0.0)
        sa[Ka] = np.minimum(sa[Ka], 0.0)
        out = {"before": _stone_model(sb, st, lab.format("before", j + 1, len(su))),
               "after": _stone_model(sa, st, lab.format("after", j + 1, len(su))),
               "drop": s_["drop"], "rows": s_["rows"], "rounds": s_["rounds"],
               "stone_left_mm3": float(s_["kept"].sum()) * st.cell ** 3, "setup": j}
    if len(c["out"]) >= 2:                          # two models per entry: keep the last few
        c["out"].pop(next(iter(c["out"])))
    c["out"][j] = out
    return out


def reach_bodies(backend, robot, station, tool, p: dict):
    """(stack, need, radius, flute) of a roughing step as rough_guards reads them, or None when they are not known
    (no collision cell, a body not coaxial)."""
    if backend is None or not getattr(backend, "checks_collision", False) or tool is None:
        return None
    from . import cell_limits, spindles
    table, _ = _stock_guard.apply_clearance(backend, station, 0.0)
    st = backend.cutter_state() if hasattr(backend, "cutter_state") else None
    body = None
    if st is not None and not st[3]:
        body = spindles.collision_cutter(tool, spindles.stickout(tool), st[1], list(st[2]))
    stack = _stock_guard.tool_stack(getattr(backend, "spindle", None), body, robot.tcp_offset)
    if stack is None:
        return None
    need = {c: table[(c, "stock")] for c in cell_limits.BODY_CLASSES}
    cutter = S.cutter_from_tool(tool, _spindle(p.get("spindle", "")))
    return stack, need, cutter.radius, cutter.flute


def reach_cut(moves, drop, clearance: float = 15.0, entry: float = 2.0, floor_z: float = 1.0) -> list:
    """The moves of a step with the cut samples `drop` (indexes) left out: after the last cut before a dropped run
    a retract along the tool axis (`clearance` mm), and at the next cut kept an approach (`clearance` over it), an
    entry (`entry` over it) and a plunge into it, as split_unfollowed makes them; the motion between the two is the
    link planner's. A dropped run after a non-cutting move is left the same way (no cut is fed from a move that
    ended over a dropped sample). The generator's non-cutting moves inside such a gap are left out too, the step's
    last move excepted (2026-12-07)."""
    dset = set(int(k) for k in drop)

    def lifted(m, dist):
        p = np.asarray(m[1], float) + S._away(m[2]) * dist
        if p[2] < floor_z:
            p = np.array([p[0], p[1], floor_z])
        return p

    def attrs(m):
        return dict(m[3]) if len(m) > 3 and isinstance(m[3], dict) else {}

    out: list = []
    lifted_ = False
    for k, m in enumerate(moves):
        if m[0] in CUT_KINDS and k in dset:
            if not lifted_ and out:
                out.append(("rapid", lifted(out[-1], clearance), np.asarray(out[-1][2], float), attrs(out[-1])))
            lifted_ = True
            continue
        if m[0] in CUT_KINDS and lifted_:
            a = np.asarray(m[2], float)
            out.append(("rapid", lifted(m, clearance), a, attrs(m)))
            out.append(("rapid", lifted(m, entry), a, attrs(m)))
            out.append(("plunge",) + tuple(m[1:]))
            lifted_ = False
            continue
        if lifted_ and k < len(moves) - 1:
            # the generator's own non-cutting moves inside a gap (the links of passes whose cuts are all beyond the
            # reach) are not posted: the link planner joins the retract to the next approach (2026-12-07: thousands
            # of such moves after the last kept cut of a setup summed the wrist travel of one free run past
            # UNWIND_DEG, which the gates refuse). The step's last move is kept: the step ends where it did.
            continue
        out.append(m)
        lifted_ = False               # a kept cut, or the generator's own non-cutting move: the pass goes on from it
    return out


def reach_report(moves, plan: dict, stack) -> dict:
    """The record of a setup's cut samples beyond the tool's reach (studio.causes "beyond_tool_reach"): count, the
    bodies that limit (by name and class), the least margin, the depth reached and wanted along the tool axis from
    the setup's highest cut sample (mm), the stone left (voxel estimate, mm3) and rows [x, y, z, body, margin]."""
    cut = [k for k, m in enumerate(moves) if m[0] in CUT_KINDS]
    drop = set(plan["drop"])
    a = np.asarray(moves[cut[0]][2], float) if cut else np.array([0.0, 0.0, 1.0])
    a = a / np.linalg.norm(a)
    h = {k: float(np.dot(np.asarray(moves[k][1], float)[:3], a)) for k in cut}
    top = max(h.values()) if h else 0.0
    kept = [k for k in cut if k not in drop]
    bodies: Dict[str, int] = {}
    classes: Dict[str, int] = {}
    for r in plan["rows"]:
        bodies[r[1]] = bodies.get(r[1], 0) + 1
        classes[r[2]] = classes.get(r[2], 0) + 1
    marg = [r[3] for r in plan["rows"] if r[3] is not None]
    return {"samples": len(drop), "cut_samples": len(cut), "bodies": bodies, "classes": classes,
            "margin_mm": round(float(min(marg)), 3) if marg else None,
            "depth_reached_mm": round(top - min(h[k] for k in kept), 3) if kept else 0.0,
            "depth_wanted_mm": round(top - min(h.values()), 3) if h else 0.0,
            "stone_left_mm3": round(float(plan["stone_left_mm3"]), 1), "rounds": int(plan["rounds"]),
            "all": bool(cut) and len(drop) >= len(cut),
            "rows": [[round(float(v), 6) for v in np.asarray(moves[r[0]][1], float)[:3]] + [r[1], r[3]]
                     for r in plan["rows"]]}


def reach_text(rep: dict) -> str:
    """The step message of a setup's samples beyond the tool's reach: the limiting body and the depth."""
    lim = max(rep["bodies"].items(), key=lambda kv: kv[1])[0] if rep["bodies"] else "?"
    return ("{} of {} cut samples beyond the tool's reach (cause beyond_tool_reach), not planned: limited by the {} "
            "({}); least body margin {} mm; depth reached {:g} mm of {:g} mm wanted along the tool axis; stone left "
            "{:.3f} dm3 (voxel estimate) held by the stone model for rest machining").format(
                rep["samples"], rep["cut_samples"], lim,
                ", ".join("{} {}".format(c, n) for c, n in sorted(rep["classes"].items())),
                "-" if rep["margin_mm"] is None else "{:.2f}".format(rep["margin_mm"]), rep["depth_reached_mm"],
                rep["depth_wanted_mm"], rep["stone_left_mm3"] / 1e6)


# ---------------------------------------------------------------- rest roughing with a long-reach tool (owner 2026-12-02)
# Step 2 after the reach-aware roughing: a statue_rest_rough step cuts ONLY the stone the roughing chain left beyond its
# tool's reach (reach_chain: the stone kept, K), with a long-reach tool, from the stone the model holds after the whole
# chain (its final stock with K kept). Re-planning the whole roughing with the long tool is the trap the what-if found
# (the planner then cuts deeper everywhere and the spindle meets the stone again): the long tool's z-level cuts are
# generated per setup on that stone (statue.rough_setup, depth per pass "rest_stepdown" from job data, no default in
# code), and a cut sample is kept only when the long tool's cutting part (tip .. flute along the axis) comes within its
# radius + one cell of a node of K still standing ("in region"). The long tool's rigid bodies get the same reach check
# as the roughing (fixed point, REACH_EPS_MM over each body clearance from the stone after the rest setup); the stone
# of every sample not kept stays (the stone after is the stone before carved by the kept cut moves only, so no stone
# is credited that no kept move sweeps). Stone of K the long tool cannot reach either stays and is reported. The kept
# cuts run in runs of consecutive kept cut samples; each run is entered from a safe plane (the stone before the setup's
# highest node along the setup axis + clearance + half a cell diagonal) straight down the tool axis to flute + entry
# over its first sample, plunged, and left back up to the plane, so no move of the step crosses stone the generator
# did not see cut. The rest setups run in the chain's order ("rest_order": setup indexes; empty = all), each on the
# stone the rest setups before it leave.
REST_KIND = "statue_rest_rough"
REST_KEY = "_rest"          # step parameter: {"rough_tool": tool_spec, "rough": bodies, "long": bodies} (program)
REST_PARAMS = (REST_KEY, "rest_stepdown", "rest_order", "rest_setups", "tool")   # the rest step's own: not the chain's
REST_ENTRY_MM = 2.0         # the plunge starts this far over the flute top of a run's first sample
CAUSE_DESCENT = "rest_descent_in_stone"   # studio.causes: a rest run whose rapid down the axis meets stone (dropped)
REST_KEPT = 2
_REST: Dict[tuple, dict] = {}
REST_LAST: Dict[int, dict] = {}     # per setup index: {"result" (statue.RoughResult), "intended", "stepdown"} of the last
#                                     statue_rest_rough step generated here (studio.rough_closure reads it, rest mode)


def rest_bodies(backend, robot, station, tool, rough_tool, p: dict) -> Optional[dict]:
    """The REST_KEY data of a rest roughing step with `tool` (the long-reach tool) mounted: the roughing tool's spec
    and both tools' (stack, need, radius, flute) as plain lists. The roughing tool's bodies are the same spindle's
    with the tip moved by the difference of the two tools' lengths out of the spindle (extension + stickout), as the
    station mounts each. None when the bodies are not known (no collision cell, a body not coaxial)."""
    from . import spindles
    lb = reach_bodies(backend, robot, station, tool, p)
    if lb is None or rough_tool is None:
        return None
    st = backend.cutter_state() if hasattr(backend, "cutter_state") else None
    if st is None or st[3]:
        return None
    ext = getattr(station, "tool_extensions", None) or {}
    e_r = float(ext.get(str(getattr(rough_tool, "id", "")), 0.0) or 0.0)
    d = (float(st[1]) + spindles.stickout(tool)) - (e_r + spindles.stickout(rough_tool))
    T = np.asarray(robot.tcp_offset, float).copy()
    T[:3, 3] = T[:3, 3] - T[:3, 2] * (d / 1000.0)        # the shorter tool's tip is nearer the flange
    body = spindles.collision_cutter(rough_tool, spindles.stickout(rough_tool), e_r, ())
    stack = _stock_guard.tool_stack(getattr(backend, "spindle", None), body, T)
    if stack is None:
        return None
    cr = S.cutter_from_tool(rough_tool, _spindle(p.get("spindle", "")))

    def plain(stk, need, r, fl):
        return [[list(s) for s in stk], {str(k): float(v) for k, v in need.items()}, float(r), float(fl)]
    return {"rough_tool": tool_spec(rough_tool), "rough": plain(stack, lb[1], cr.radius, cr.flute),
            "long": plain(*lb)}


def _bodies(b):
    stk, need, r, fl = b
    return [(str(s[0]), str(s[1]), float(s[2]), float(s[3]), float(s[4])) for s in stk], dict(need), float(r), \
        float(fl)


def reach_kept(tris, tool, stock, gp: dict, stack, need: dict, radius: float, flute: float):
    """(chain, setups, K): the nodes of the chain's stock kept as stone beyond the tool's reach by all its setups
    (reach_chain run to the last setup; all False when nothing is beyond the reach)."""
    ch, su = _chain_of(tris, tool, stock, gp)
    if not su:
        raise ValueError("the rest roughing needs the roughing chain's setups")
    reach_chain(tris, tool, stock, dict(gp, index=len(su) - 1), stack, need, radius, flute)
    c = _REACH.get(_reach_base(ch, stack, need, radius, flute))
    K = c["K"].copy() if c is not None and len(c["setups"]) >= len(su) else np.zeros(ch["stock"].sdf.shape, bool)
    return ch, su, K


def _dilate(mask, steps: int) -> np.ndarray:
    """mask grown by every node within `steps` cells (a ball stencil, by slicing)."""
    out = mask.copy()
    n = int(steps)
    sh = mask.shape
    for dx in range(-n, n + 1):
        for dy in range(-n, n + 1):
            for dz in range(-n, n + 1):
                if dx * dx + dy * dy + dz * dz > n * n or not (dx or dy or dz):
                    continue
                src = tuple(slice(max(0, -d), s - max(0, d)) for d, s in zip((dx, dy, dz), sh))
                dst = tuple(slice(max(0, d), s - max(0, -d)) for d, s in zip((dx, dy, dz), sh))
                out[dst] |= mask[src]
    return out


def rest_region(moves, K, origin, cell: float, radius: float, flute: float) -> np.ndarray:
    """Per move: True for a cut sample whose cutting part (axis points tip .. flute, half a cell apart) comes within
    radius + one cell of a node of K (the nearest node of an axis point in K grown by that much)."""
    out = np.zeros(len(moves), bool)
    if not K.any():
        return out
    Kd = _dilate(K, int(math.ceil((float(radius) + float(cell)) / float(cell))))
    ts = np.linspace(0.0, float(flute), max(int(math.ceil(float(flute) / (0.5 * cell))), 1) + 1)
    sh = np.array(K.shape)
    o = np.asarray(origin, float)
    for k, m in enumerate(moves):
        if m[0] not in CUT_KINDS:
            continue
        a = np.asarray(m[2], float)[:3]
        a = a / np.linalg.norm(a)
        P = np.asarray(m[1], float)[:3] + ts[:, None] * a
        g = np.rint((P - o) / cell).astype(int)
        inside = np.all((g >= 0) & (g < sh), axis=1)
        if inside.any():
            gi = g[inside]
            out[k] = bool(Kd[gi[:, 0], gi[:, 1], gi[:, 2]].any())
    return out


def rest_stone_reach(stone, origin, cell: float, radius: float) -> np.ndarray:
    """The nodes within the cutting part's radius of a node of `stone` (a bool grid): a tool axis over one of them
    has stone within its cutting part. The ball stencil of _dilate, radius rounded up to whole cells."""
    return _dilate(np.asarray(stone, bool), int(math.ceil(float(radius) / float(cell))))


def rest_entry_over(reach, stone, origin, cell: float, radius: float, p, a, lo: float, hi: float) -> Optional[float]:
    """The highest axial offset s in [lo, hi] of a node of `stone` (a bool grid) that lies within `radius` of the axis
    through the point `p` along the unit vector `a` (the cutting part, a cylinder over the offsets of the axis up
    to the flute, meets it), or None when no node does. `reach` (rest_stone_reach of `stone`) tells where to look:
    the axis points half a cell apart outside it have no stone within the radius, so only the stretch that touches it
    is read node by node. Outside the grid is clear."""
    ts = np.arange(float(lo), float(hi) + 0.5 * float(cell), 0.5 * float(cell))
    P = np.asarray(p, float)[:3] + ts[:, None] * np.asarray(a, float)[None, :]
    g = np.rint((P - np.asarray(origin, float)) / float(cell)).astype(int)
    ok = np.all((g >= 0) & (g < np.array(reach.shape)), axis=1)
    hit = np.zeros(len(ts), bool)
    if ok.any():
        gi = g[ok]
        hit[ok] = reach[gi[:, 0], gi[:, 1], gi[:, 2]]
    if not hit.any():
        return None
    n = int(math.ceil(float(radius) / float(cell))) + 1
    lo_i = np.maximum(g[hit].min(axis=0) - n, 0)
    hi_i = np.minimum(g[hit].max(axis=0) + n + 1, np.array(stone.shape))
    idx = np.argwhere(np.asarray(stone)[lo_i[0]:hi_i[0], lo_i[1]:hi_i[1], lo_i[2]:hi_i[2]]) + lo_i
    if not len(idx):
        return None
    d = np.asarray(origin, float) + idx * float(cell) - np.asarray(p, float)[:3]
    s = d @ np.asarray(a, float)
    perp = np.linalg.norm(d - s[:, None] * np.asarray(a, float)[None, :], axis=1)
    m = (perp <= float(radius)) & (s >= float(lo)) & (s <= float(hi))
    return float(s[m].max()) if m.any() else None

def rest_moves(moves, keep, top: float, entry: float = REST_ENTRY_MM, flute: float = 0.0, stone=None,
               report: Optional[dict] = None) -> list:
    """The moves of a rest setup: each run of consecutive kept cut samples (keep[k]) entered from the safe plane at
    `top` along its tool axis (a rapid over its first sample on the plane, a rapid down to flute + entry over it, a
    plunge into it), its cuts as generated, a rapid back up to the plane.

    `stone` (2026-12-03, per-tool floors P2): (reach, stone, origin, cell, radius) of the stone present before the setup
    (stone: its nodes; reach: rest_stone_reach of them for the cutting part's radius). The rapid down the axis over a run's first sample
    is checked for the cutting part: its cylinder, from the tip up the flute, over the whole way from the plane to the
    height where the rapid ends. On contact the entry starts at the first height whose cutting part stands over all of
    the stone on the column (half a cell over the highest stone node within the part's radius of the axis; the plunge
    then starts there), and a run for which no such height lies under the plane is dropped: it is not in the moves.
    `report` (a dict, with `stone`) gets "dropped": (first, last) indexes into `moves` of each run dropped, and
    "raised": (index of the run's first sample, height over it before, after) of each run entered higher."""
    out: list = []

    def attrs(m):
        return dict(m[3]) if len(m) > 3 and isinstance(m[3], dict) else {}

    def at(p, a, h):
        return np.asarray(p, float)[:3] + a * h

    run_open = None
    skip_to = -1                       # the samples up to this index belong to a run that is dropped
    for k, m in enumerate(moves):
        if k <= skip_to:
            continue
        if m[0] in CUT_KINDS and keep[k]:
            a = np.asarray(m[2], float)[:3]
            a = a / np.linalg.norm(a)
            if run_open is None:
                p = np.asarray(m[1], float)[:3]
                up = max(top - float(p @ a), 0.0)
                h0 = min(float(flute) + float(entry), up)
                h1 = h0
                if stone is not None:
                    reach, snodes, origin, cell, radius = stone
                    over = rest_entry_over(reach, snodes, origin, cell, radius, p, a, h0, up + float(flute))
                    if over is not None:
                        h1 = over + 0.5 * float(cell)
                        if report is not None and h1 <= up:
                            report.setdefault("raised", []).append((k, h0, h1))
                if h1 > up:                       # no height under the plane clears the stone: the run is dropped
                    b = k
                    while b + 1 < len(moves) and moves[b + 1][0] in CUT_KINDS and keep[b + 1]:
                        b += 1
                    if report is not None:
                        report.setdefault("dropped", []).append((k, b))
                    skip_to = b
                    continue
                out.append(("rapid", at(p, a, up), a, attrs(m)))
                out.append(("rapid", at(p, a, h1), a, attrs(m)))
                out.append(("plunge",) + tuple(m[1:]))
            else:
                out.append(m)
            run_open = m
            continue
        if run_open is not None:
            p, a = np.asarray(run_open[1], float)[:3], np.asarray(run_open[2], float)[:3]
            a = a / np.linalg.norm(a)
            out.append(("rapid", at(p, a, max(top - float(p @ a), 0.0)), a, attrs(run_open)))
            run_open = None
    if run_open is not None:
        p, a = np.asarray(run_open[1], float)[:3], np.asarray(run_open[2], float)[:3]
        a = a / np.linalg.norm(a)
        out.append(("rapid", at(p, a, max(top - float(p @ a), 0.0)), a, attrs(run_open)))
    return out

def _carve(sdf, st, moves, radius: float, flute: float, corner: float = 0.0) -> np.ndarray:
    """The stock values `sdf` carved by the cut moves of `moves` only (from each move's start to its end)."""
    s = SdfStock(np.array(sdf, np.float32, copy=True), st.origin, st.cell, st.band)
    for k in range(1, len(moves)):
        if moves[k][0] in CUT_KINDS:
            s.cut_cylinder(np.asarray(moves[k - 1][1], float)[:3], np.asarray(moves[k][1], float)[:3],
                           np.asarray(moves[k][2], float)[:3], float(radius), float(flute), corner)
    return s.sdf


REST_TARGET_CHUNK = 400000     # stone nodes per distance query of rest_target


def rest_target(V, F, sdf, st, allowance: float, K=None) -> np.ndarray:
    """The rest target T (2026-12-03, per-tool floors P2): the nodes of the stone the chain leaves (`sdf`, the stock
    values after it; stone where the value is under half a cell diagonal, as everywhere here) that lie more than the
    allowance over the part, plus one cell: the stone the finishing stage was not meant to take (the allowance is
    what it takes). One cell is the voxel stock's own resolution (a node of the allowance shell reads up to a cell
    over it and the distance field is good to about a third of one): the shell itself is not a target. Whatever
    held the stone (the roughing tool's reach, a floor of the chain, a collision, a link) does not matter: it is stone
    over the allowance. `K`, the stone beyond the roughing tool's reach (reach_kept), is part of T when given (it
    lies over the allowance by construction; the union keeps it whatever the cell term decides)."""
    h = st.cell * math.sqrt(3.0) / 2
    stone = np.asarray(sdf) < h
    T = np.zeros(stone.shape, bool)
    idx = np.argwhere(stone)
    if len(idx):
        # a grid that reaches beyond the stone: the field reads a lower bound outside its grid (statue.Field)
        f = S.mesh_field(V, F, st.cell, float(allowance) + 4 * st.cell, margin=float(allowance) + 4 * st.cell)
        lim = float(allowance) + float(st.cell)
        for a in range(0, len(idx), REST_TARGET_CHUNK):
            ii = idx[a:a + REST_TARGET_CHUNK]
            T[tuple(ii.T)] = f.dist(np.asarray(st.origin, float) + ii * float(st.cell)) > lim
    return T if K is None else (T | np.asarray(K, bool))


def rest_setup(V, F, su, opt: dict, sdf_before, st, cutter, stepdown, stepover, allowance, clearance, cell, obst, q,
               fld, floor, K, stack, need, label: str, T=None) -> dict:
    """One rest setup (section text). The cut samples kept are those whose cutting part comes within reach of the
    stone target T (rest_target; K when none is given). Returns {"moves", "after" (stock values), "kept", "drop_region",
    "drop_reach", "rows", "rounds", "cut_samples", "stone_removed_mm3", "stone_beyond_mm3", "beyond_samples"}."""
    h = st.cell * math.sqrt(3.0) / 2
    s = SdfStock(np.array(sdf_before, np.float32, copy=True), st.origin, st.cell, st.band)
    res = S.rough_setup(V, F, su, s, cutter, float(stepdown), float(stepover), float(allowance), float(clearance),
                        float(cell), obst, q, part_field=fld, floor=floor, leadin=opt.get("leadin"),
                        retract=opt.get("retract"), plane=opt.get("plane"), lift=opt.get("lift"))
    moves = list(res.moves)
    stone_b = np.asarray(sdf_before) < h
    Kn = K & stone_b
    Tn = Kn if T is None else (np.asarray(T, bool) & stone_b)      # the stone the long tool is asked for
    reg = rest_region(moves, Tn, st.origin, st.cell, cutter.radius, cutter.flute)
    cut = np.array([k for k, m in enumerate(moves) if m[0] in CUT_KINDS], int)
    keep = reg.copy()
    ax = np.asarray(su.axis, float) if hasattr(su, "axis") else np.asarray(moves[cut[0]][2], float)[:3] \
        if len(cut) else np.array([0.0, 0.0, 1.0])
    ax = ax / np.linalg.norm(ax)
    idx = np.argwhere(stone_b)
    top = (float(np.max((st.origin + idx * st.cell) @ ax)) if len(idx) else 0.0) + float(clearance) + h
    rows: Dict[int, list] = {}
    rounds = 0
    tips = np.array([np.asarray(moves[k][1], float)[:3] for k in cut]).reshape(-1, 3)
    axes = np.array([np.asarray(moves[k][2], float)[:3] for k in cut]).reshape(-1, 3)
    if len(axes):
        axes = axes / np.linalg.norm(axes, axis=1, keepdims=True)
    # the stone before the setup, as the descent check reads it: the cutting part's reach over the nodes of stone
    reach = rest_stone_reach(stone_b, st.origin, st.cell, cutter.radius) if keep.any() else None
    descent: List[int] = []           # kept samples of runs the descent check dropped (rest_descent_in_stone)
    raised: list = []
    while True:
        rep_d: dict = {}
        mv = rest_moves(moves, keep, top, flute=cutter.flute, report=rep_d,
                        stone=None if reach is None else (reach, stone_b, st.origin, st.cell, cutter.radius))
        if rep_d.get("dropped"):
            for a_, b_ in rep_d["dropped"]:
                for k_ in range(a_, b_ + 1):
                    if keep[k_] and moves[k_][0] in CUT_KINDS:
                        keep[k_] = False
                        descent.append(k_)
            continue                  # the moves again without them
        raised = rep_d.get("raised", [])
        after = _carve(sdf_before, st, mv, cutter.radius, cutter.flute)
        live = np.nonzero(keep[cut])[0] if len(cut) else np.zeros(0, int)
        if not len(live):
            break
        g = _stock_guard.StockGuard(None, None, np.eye(4), np.eye(4), 0.0, _stone_model(after, st, label), stack, need)
        m, b = g.body_margins(tips[live], axes[live])
        new = live[~(m >= REACH_EPS_MM)]
        if not len(new):
            break
        rounds += 1
        if rounds > REACH_ROUNDS_MAX:
            raise RuntimeError("{}: the reach check found no fixed point in {} rounds".format(label, REACH_ROUNDS_MAX))
        for j, mm, bb in zip(live, m, b):
            if not (mm >= REACH_EPS_MM):
                nm, cls = (stack[int(bb)][0], stack[int(bb)][1]) if 0 <= int(bb) < len(stack) else ("", "spindle")
                rows[int(cut[j])] = [int(cut[j]), str(nm), str(cls), _num_or_none(mm),
                                     [round(float(v), 6) for v in tips[j]]]
        keep[cut[new]] = False
    stone_a = after < h
    cell3 = st.cell ** 3
    # the cuts this setup means to make (the generated cut samples kept), as pieces: the closure takes out the ones
    # of these that the plan does not post (studio.rough_closure, rest mode), not the ones given up here
    meant = keep.copy()
    meant[descent] = True                  # a run the descent check dropped was meant too: the closure floors it
    intended = rough_posted(moves, [np.zeros(6)] * len(moves), [bool(v) for v in meant])
    return {"moves": mv, "after": after, "result": res, "intended": intended, "kept": [int(k) for k in np.nonzero(keep)[0]],
            "drop_region": int((~reg[cut]).sum()) if len(cut) else 0, "drop_reach": len(rows),
            "drop_descent": len(descent), "descent_raised": len(raised),
            "descent_raised_mm": round(max((b - a for _, a, b in raised), default=0.0), 3),
            "descent_rows": [[round(float(v), 6) for v in np.asarray(moves[k][1], float)[:3]] +
                             [CAUSE_DESCENT, LEDGER_ROW] for k in sorted(descent)],
            "rows": [rows[k] for k in sorted(rows)], "rounds": rounds, "cut_samples": int(keep.sum()),
            "generated_cut_samples": int(len(cut)),
            "stone_removed_mm3": float((stone_b & ~stone_a).sum()) * cell3,
            "stone_beyond_mm3": float((Kn & stone_a).sum()) * cell3,
            "stone_beyond_before_mm3": float(Kn.sum()) * cell3,
            "stone_target_before_mm3": float(Tn.sum()) * cell3, "stone_target_left_mm3": float((Tn & stone_a).sum()) * cell3,
            "top_mm": top}


def rest_setups_of(text, su) -> List[dict]:
    """The options the rest step states per setup of the roughing chain `su` (parse_setups tuples): a list of dicts,
    one per setup. `text` is a setups text of the same grammar as the chain's ("table,tilt,floor=<file>#<sha256>")
    that holds the same setups in the same order (table and tilt equal): the rest tool's floors. Empty text = no rest
    options, so no floor (the default). A different setup list is an error: a floor is read for the setup it is for."""
    rs = parse_setups(text)
    if not rs:
        return [{} for _ in su]
    if len(rs) != len(su) or any(abs(float(a[0]) - float(b[0])) > 1e-6 or abs(float(a[1]) - float(b[1])) > 1e-6
                                 for a, b in zip(rs, su)):
        raise ValueError("rest_setups holds {} setups ({}) where the roughing chain has {} ({}): the same setups in "
                         "the same order, each with the rest tool's own floor".format(
                             len(rs), setups_text(rs), len(su), setups_text([s[:2] for s in su])))
    return [dict(r[2]) if len(r) > 2 else {} for r in rs]


def rest_rough(tris, tool, stock, gp: dict) -> dict:
    """The rest setup gp["index"] (section text), the rest setups before it in "rest_order" made first. Returns
    rest_setup's dict for it with "before" (stock values), "setup" and "report" (plain data for the record)."""
    data = gp.get(REST_KEY)
    if not data:
        raise ValueError("the rest roughing step needs the roughing tool's and the long tool's bodies (a collision "
                         "cell and a roughing tool; studio.program fills them)")
    sd = gp.get("rest_stepdown")
    if sd is None or isinstance(sd, bool) or not (float(sd) > 0 and math.isfinite(float(sd))):
        raise ValueError("rest_stepdown: the long-reach tool's depth per pass (mm > 0) from job data; not set "
                         "(no default in code)")
    rtool = _spec_tool(data["rough_tool"])
    rstack, rneed, rrad, rfl = _bodies(data["rough"])
    lstack, lneed, _lr, _lf = _bodies(data["long"])
    cgp = {k: v for k, v in gp.items() if k not in REST_PARAMS}
    ch, su, K = reach_kept(tris, rtool, stock, cgp, rstack, rneed, rrad, rfl)
    n = len(su)
    ropt = rest_setups_of(gp.get("rest_setups"), su)
    order_t = str(gp.get("rest_order", "") or "").strip()
    order = [int(v) for v in order_t.replace(";", ",").split(",") if v.strip()] if order_t else list(range(n))
    if any(not 0 <= v < n for v in order) or len(set(order)) != len(order):
        raise ValueError("rest_order {!r}: setup indexes 0..{} once each".format(order_t, n - 1))
    j = int(gp.get("index", 0) or 0)
    if j not in order:
        raise ValueError("index {} is not in rest_order {}".format(j, order))
    d = dict(stepover=8.0, allowance=2.0, cell=0.0, facing_deg=180.0, table_radius=0.0, table_height=40.0,
             clearance=20.0)
    d.update({k_: cgp[k_] for k_ in d if k_ in cgp})
    spindle = str(gp.get("spindle", "") or "")
    cutter = S.cutter_from_tool(tool, _spindle(spindle))
    key = (_reach_base(ch, rstack, rneed, rrad, rfl), str(getattr(tool, "id", "")), float(tool.diameter),
           round(float(cutter.flute), 6), round(float(cutter.stickout), 6), tuple(lstack),
           tuple(sorted(lneed.items())), float(sd), float(gp.get("stepover", 8.0)), float(gp.get("allowance", 2.0)),
           tuple(order), tuple(tuple(sorted(o.items())) for o in ropt))
    if key not in _REST:
        while len(_REST) >= REST_KEPT:
            _REST.pop(next(iter(_REST)))
        st = ch["stock"]
        sdf0 = rough_stock_at(ch, n)
        sdf0[K] = np.minimum(sdf0[K], 0.0)
        _mk, (V0, F0) = _mesh(tris)
        _REST[key] = {"sdf": sdf0, "out": {}, "K": K, "T": rest_target(V0, F0, sdf0, st, float(d["allowance"]), K)}
    c = _REST[key]
    if j in c["out"]:
        return c["out"][j]
    mk, (V, F) = _mesh(tris)
    st = ch["stock"]
    cell = float(d["cell"] or st.cell)
    obst = [S.table_mesh(float(d["table_radius"]), float(d["table_height"]))] if float(d["table_radius"]) > 0 else []
    qm = S.MeshQuery(V, F, max(cell, 1.0) * 2)
    fld = S.mesh_field(V, F, st.cell, cutter.radius + cutter.flute + 4 * st.cell)
    for i in order[:order.index(j) + 1]:
        if i in c["out"]:
            continue
        s_ = su[i]
        tb, tl = float(s_[0]), float(s_[1])
        # floors belong to a tool (2026-12-03): the R20 chain's floor stays in the chain (it defines the stone after
        # it) and the rest tool takes its own (rest_setups); the other options (lead-in, retract, plane, lift) are the
        # chain's unless the rest setup states them
        opt = dict(s_[2]) if len(s_) > 2 else {}
        opt.pop("floor", None)
        opt.update(ropt[i])
        axv = S.facing_axis(tb, tl, float(d["facing_deg"]))
        setup = S.Setup(tb, tl, axv, S.frame_z(axv))
        floor = load_floor(opt["floor"]) if "floor" in opt else None
        lab = "the stone after rest roughing setup {} of {}".format(i + 1, n)
        before = c["sdf"]
        r = rest_setup(V, F, setup, opt, before, st, cutter, sd, d["stepover"], d["allowance"], d["clearance"], cell,
                       obst, qm, fld, floor, K, lstack, lneed, lab, T=c["T"])
        r["before"], r["setup"] = before, i
        r["report"] = {"setup": i, "cut_samples": r["cut_samples"], "generated_cut_samples": r["generated_cut_samples"],
                       "outside_region": r["drop_region"], "beyond_long_tool_reach": r["drop_reach"],
                       "stone_removed_mm3": round(r["stone_removed_mm3"], 1),
                       "stone_still_beyond_reach_mm3": round(r["stone_beyond_mm3"], 1),
                       "stone_beyond_reach_before_mm3": round(r["stone_beyond_before_mm3"], 1),
                       "stone_target_before_mm3": round(r["stone_target_before_mm3"], 1),
                       "stone_target_left_mm3": round(r["stone_target_left_mm3"], 1),
                       "descent_raised_runs": r["descent_raised"], "descent_raised_mm": r["descent_raised_mm"],
                       "descent_dropped_samples": r["drop_descent"],
                       "rounds": r["rounds"], "stepdown_mm": float(sd), "tool": str(getattr(tool, "id", "")),
                       "rows": [list(row[4]) + [row[1], row[3]] for row in r["rows"]]}
        c["sdf"] = r["after"]
        c["out"][i] = r
    return c["out"][j]


def rest_models(tris, tool, stock, gp: dict):
    """(stone before, stone after) the rest setup gp["index"] (StockModel)."""
    r = rest_rough(tris, tool, stock, gp)
    st = _chain_of(tris, _spec_tool(gp[REST_KEY]["rough_tool"]), stock,
                   {k: v for k, v in gp.items() if k not in REST_PARAMS})[0]["stock"]
    n = r["setup"] + 1
    return (_stone_model(r["before"], st, "the stone before rest roughing setup {}".format(n)),
            _stone_model(r["after"], st, "the stone after rest roughing setup {}".format(n)))


def statue_rest_rough(tris, mesh, tool, stock, setups="", index=0, facing_offset=0.0, **p):
    """Rest roughing with a long-reach tool of setup `index` of the roughing chain's `setups` (section text): only the
    stone the chain left beyond its tool's reach. The tool axis is the setup's axis (a setup step with its yaw)."""
    su = parse_setups(setups)
    if not su:
        raise ValueError("statue_rest_rough needs the roughing chain's setups 'table,tilt; ...'")
    if not 0 <= int(index) < len(su):
        raise ValueError("index {} is outside 0..{}".format(index, len(su) - 1))
    t0 = time.perf_counter()
    r = rest_rough(tris, tool, stock, dict(p, setups=setups, index=int(index)))
    REPORTS["statue_rest_rough[{}]".format(int(index))] = dict(r["report"], plan_s=round(time.perf_counter() - t0, 1))
    REST_LAST[int(index)] = {"result": r["result"], "intended": r["intended"], "stepdown": float(p["rest_stepdown"]),
                             "descent_rows": r["descent_rows"]}
    _LAST_STEP["key"] = "statue_rest_rough[{}]".format(int(index))
    _LAST_STEP["chord"] = None
    _LAST_STEP["guard"] = None
    return _tag(r["moves"], su[int(index)][0] + float(facing_offset or 0.0))


def rough_end_check(gb, ga, kinds, qs, oks, e_rad, cut=("feed", "plunge")) -> dict:
    """The stone present at a roughing step's two ends (section text), marked in place on oks: the first sample, when
    it is not a cut, against the stone before the setup (gb), the last sample, when it is not a cut, against the stone
    after it (ga), every tool body and the cutting part; the robot's links on the motion from the first sample to the
    first cut (gb) and from the last cut to the last sample (ga). A sample that fails is marked not reached; the
    step's ends are then trimmed and counted as left out (program._dead_ends), never passed.
    Every cut sample (O71, owner 2026-11-30): the robot's links and the rigid tool bodies (not the cutting part)
    against the stone after the setup (ga), with the same clearances. That stone stands at every cut of the setup
    (the stone only gets less), so a cut under the clearance from it is in contact or too near; it is marked not
    reached, as a cut the robot cannot reach, and left out (the links plan around it). Stone that a later cut of the
    same setup removes is not in ga: this check is necessary, not complete. Returns the counts, and per cut sample it
    marks (2026-12-02, the cause ledger of the unreachable samples) "cut_rows": [sample index, cause (studio.causes:
    tool_body_stone_<class> of the body with the least margin, or arm_stone), body or link name, gap mm (a lower
    bound), clearance mm] each."""
    n = len(kinds)
    rep = {"leadin_start": 0, "retract_end": 0, "arm_leadin": 0, "arm_retract": 0, "cut_arm": 0, "cut_body": 0,
           "cut_swept": 0, "cut_rows": []}
    cuts = [k for k in range(n) if kinds[k] in cut]
    if not cuts:
        return rep
    f, l_ = cuts[0], cuts[-1]
    Q = np.asarray(qs, float).reshape(n, -1)
    E = np.asarray(e_rad, float).reshape(n)
    ck = np.asarray([k for k in cuts if oks[k]], int)
    if len(ck):
        tips, axes = ga._part_poses_many(ga.robot.tcp_many(Q[ck]), E[ck])
        bad_b = ~(ga.gaps_at(tips, axes)[0] >= 0)
        bad_a = np.zeros(len(ck), bool)
        rest = np.nonzero(~bad_b)[0]
        am = ag = al = None
        if len(rest):
            am, ag, al = ga.arm_gaps(Q[ck[rest]], E[ck[rest]])
            bad_a[rest] = ~(am >= 0)
        for j in np.nonzero(bad_b | bad_a)[0]:
            oks[int(ck[j])] = False
        rep["cut_body"], rep["cut_arm"] = int(bad_b.sum()), int(bad_a.sum())
        rep["cut_rows"] = _cut_rows(ga, ck, tips, axes, bad_b, bad_a, rest, ag, al)
    if hasattr(ga, "cut_moves_hit"):
        lim_r = math.radians(ROUGH_CUT_JUMP_DEG) + 1e-12
        pairs = [j for j in range(1, n)
                 if kinds[j] == "feed" and kinds[j - 1] in cut and oks[j - 1] and oks[j]
                 and float(np.max(np.abs(Q[j] - Q[j - 1]))) <= lim_r]
        if pairs:
            pa = np.array([j - 1 for j in pairs], int)
            pb = np.array(pairs, int)
            hit_sw = ga.cut_moves_hit(Q[pa], Q[pb], E[pa], E[pb], endpoints_checked=True)
            sw_rows = []
            for j, h in zip(pairs, hit_sw):
                if h and oks[j - 1]:
                    oks[j] = False
                    rep["cut_swept"] += 1
                    sw_rows.append(_swept_cut_row(ga, j, Q[j - 1], Q[j], float(E[j - 1]), float(E[j])))
            if sw_rows:
                rep["cut_rows"] = sorted(rep["cut_rows"] + sw_rows, key=lambda r: r[0])
    if f > 0 and oks[0] and gb.hits(Q[:1], E[:1])[0]:
        oks[0] = False
        rep["leadin_start"] = 1
    if l_ < n - 1 and oks[n - 1] and ga.hits(Q[-1:], E[-1:])[0]:
        oks[n - 1] = False
        rep["retract_end"] = 1
    for j in range(1, f + 1):                 # the lead-in: a failing motion takes the sample before it out
        if oks[j - 1] and oks[j] and gb._arm_swept(Q[j - 1], Q[j], E[j - 1], E[j]):
            oks[j - 1] = False
            rep["arm_leadin"] += 1
    for j in range(l_ + 1, n):                # the retract: a failing motion takes the sample after it out
        if oks[j - 1] and oks[j] and ga._arm_swept(Q[j - 1], Q[j], E[j - 1], E[j]):
            oks[j] = False
            rep["arm_retract"] += 1
    return rep


def _num_or_none(v) -> Optional[float]:
    v = float(v)
    return round(v, 3) if math.isfinite(v) else None


def _swept_cut_row(ga, idx: int, qa, qb, ea: float, eb: float) -> list:
    """Typed cut_rows entry for a roughing cut move (idx - 1 -> idx) refused on its inter-sample sweep (O99)."""
    ts = np.linspace(0.0, 1.0, 17)[1:-1]
    Qs = np.asarray(qa, float)[None] + (np.asarray(qb, float) - np.asarray(qa, float))[None] * ts[:, None]
    Es = float(ea) + (float(eb) - float(ea)) * ts
    tips, axes = ga._part_poses_many(ga.robot.tcp_many(Qs), Es)
    stack = list(getattr(ga, "stack", None) or [])
    clear = dict(getattr(ga, "clearance", None) or {})
    if len(stack) and hasattr(ga, "body_margins") and hasattr(ga, "_body_need"):
        marg, body = ga.body_margins(tips, axes)
        k = int(np.argmin(np.where(np.isnan(marg), -np.inf, marg)))
        if not (marg[k] >= 0):
            b = int(body[k])
            need = np.asarray(ga._body_need(), float)
            nm, cls = (stack[b][0], stack[b][1]) if 0 <= b < len(stack) else ("", "spindle")
            cause = "tool_body_stone_" + (cls if cls in ("shank", "holder", "spindle") else "spindle")
            c = float(need[b]) if 0 <= b < len(need) else None
            return [int(idx), cause, str(nm), None if c is None else _num_or_none(float(marg[k]) + c),
                    None if c is None else round(c, 3)]
    if getattr(ga, "arm", None) is not None:
        am, ag, al = ga.arm_gaps(Qs, Es)
        k = int(np.argmin(np.where(np.isnan(am), -np.inf, am)))
        if not (am[k] >= 0):
            arm_c = round(float(clear["arm"]), 3) if "arm" in clear else None
            return [int(idx), "arm_stone", str(al[k]), _num_or_none(ag[k]), arm_c]
    nm, cls = (stack[0][0], stack[0][1]) if stack else ("", "spindle")
    cause = "tool_body_stone_" + (cls if cls in ("shank", "holder", "spindle") else "spindle")
    c = round(float(clear[cls]), 3) if cls in clear else None
    return [int(idx), cause, str(nm), None, c]


def _cut_rows(ga, ck, tips, axes, bad_b, bad_a, rest, ag, al) -> list:
    """The rows of rough_end_check's "cut_rows": per cut sample it marks, its cause, body, gap and clearance (a
    report of the check as it ran; no check is added). A NaN gap (not known to be clear) is None. A guard without
    the body detail (body_margins, stack, clearance) gives the cause with no body, gap or clearance."""
    rows = []
    jb = np.nonzero(bad_b)[0]
    stack = list(getattr(ga, "stack", None) or [])
    clear = dict(getattr(ga, "clearance", None) or {})
    if len(jb):
        if hasattr(ga, "body_margins") and hasattr(ga, "_body_need"):
            marg, body = ga.body_margins(tips[jb], axes[jb])
            need = np.asarray(ga._body_need(), float)
        else:
            marg, body, need = np.full(len(jb), np.nan), np.full(len(jb), -1), np.zeros(0)
        for j, m, b in zip(jb, marg, body):
            b = int(b)
            nm, cls = (stack[b][0], stack[b][1]) if 0 <= b < len(stack) else ("", "spindle")
            cause = "tool_body_stone_" + (cls if cls in ("shank", "holder", "spindle") else "spindle")
            c = float(need[b]) if 0 <= b < len(need) else None
            rows.append([int(ck[j]), cause, str(nm), None if c is None else _num_or_none(float(m) + c),
                         None if c is None else round(c, 3)])
    if len(rest) and ag is not None:
        arm_c = round(float(clear["arm"]), 3) if "arm" in clear else None
        for r_, j in enumerate(rest):
            if bad_a[j]:
                rows.append([int(ck[j]), "arm_stone", str(al[r_]), _num_or_none(ag[r_]), arm_c])
    return sorted(rows, key=lambda r: r[0])


# ---------------------------------------------------------------- the roughing cuts as posted
# What a planned roughing step posts of its cuts, by position (planner round 10 stage 2). The stone model credits a
# roughing cut only when it is in this list (studio.stock_guard.swept_of), and tools/rough_close.py takes out of the
# next plan the generated cuts that are not. A cut counts from positive evidence alone: a tool tip the plan reaches,
# on the line of a generated row at its level. Whatever the planner dropped, trimmed, refused or marked, at whatever
# stage, is simply not in the list.
ROUGH_ON_ROW_MM = 1e-4        # a posted tip is on a generated row line and level within this (the posted tips are the
#                              generated points and points on the straight line between them; a numerical value)
ROUGH_CUT_JUMP_DEG = 10.0     # studio.program add() marks a cut sample after a larger joint step unreachable
LEDGER_ROW = "ledger"         # 5th item of a roughing record "left" row that rough_cut_report adds for a sample that
#                               is not posted for a cause that no left_at row holds (beyond reach, O71, joint jump)

# ---------------------------------------------------------------- the step's end postures and the links (2026-12-02)
# PLANNER_MATH.md section 5: a link cannot leave a posture that already touches something. The spin and posture of a
# step's last samples were chosen for the cut alone; the end posture must also keep the link-start clearance (the
# clearances the link check uses: robot links, tool bodies, the cutting part's rough_cutter_clearance) from the
# stone left after the setup, and the first posture the link-goal clearance from the stone before it.
END_SPIN_STEP_DEG = 5.0       # spin change per sample while a changed end posture walks back to the step's own
END_WALK_MAX = 400            # samples walked at most from a changed end before it meets the step's own postures


def _ang(a: float) -> float:
    return (float(a) + math.pi) % (2.0 * math.pi) - math.pi


def clear_step_ends(robot, moves, qs, oks, chosen, e_deg, yaw0: float, work, F, spins, lim: float, end_bad_last,
                    end_bad_first, sample_bad, walk_max: int = END_WALK_MAX,
                    spin_step: float = math.radians(END_SPIN_STEP_DEG), within_step: bool = False) -> dict:
    """The end postures of a step (its last and first reached samples) chosen with the link clearance as a
    constraint, in place on qs and chosen. An end that fails its link check (end_bad_last(q, e_rad): the link-start
    check against the stone after the setup; end_bad_first: the link-goal check against the stone before it; None
    = not checked) is solved again: every spin (the step's spins, nearest the chosen one first) and every
    closed-form IK branch of its pose that passes the link check and sample_bad(q, e_rad, k) (the checks of a
    sample of the step: cell, stone) is a candidate; from it the samples towards the inside of the step are solved
    again, the spin turned back towards each sample's own by at most spin_step per sample, each sample within the
    joint step `lim` of the one before and passing sample_bad, until a re-solved sample is within `lim` of the
    step's own posture there (the step then continues as solved). A candidate that does not meet the step's own
    postures within walk_max samples, or meets a sample not reached, is not taken. No clearance is loosened: an end
    is changed only to a posture that passes every check, else it stays as it was (the link is then refused and
    typed). `within_step`: every re-solved joint stays inside the range the step's own reached postures span (so the
    wrist turn and cable allowance the step was planned with hold). Returns {"last" | "first": "clear" | "fixed" |
    "not found", "<end>_tried": candidates, "<end>_samples": samples changed, "changed": [indexes]}."""
    from . import analytic_ik
    rep: dict = {"changed": []}
    n = len(qs)
    reached = [k for k in range(n) if oks[k]]
    if not reached or chosen is None or len(chosen) != n:
        return rep
    Fr, wk = _frames(work, F, yaw0)
    aik = analytic_ik.for_robot(robot) if robot.dof == 6 else None
    lo, hi = np.asarray(robot.lower, float), np.asarray(robot.upper, float)
    if within_step:
        R = np.asarray([qs[k] for k in reached], float)
        lo, hi = np.maximum(lo, R.min(axis=0)), np.minimum(hi, R.max(axis=0))
    sp_all = sorted({float(s) for s in spins})

    def pose(k, s):
        return _pose_of(moves[k], e_deg[k], yaw0, Fr, wk, s)

    def branches(T, near):
        out = []
        if aik is not None:
            out = [np.asarray(b, float) for b in aik.branches(analytic_ik.tool0_targets(robot, T), near)]
        qq, ok = robot.solve_pose(T, near)
        if ok:
            out.append(np.asarray(qq, float))
        out = [b for b in out if np.all(b >= lo - 1e-9) and np.all(b <= hi + 1e-9)]
        return sorted(out, key=lambda b: float(np.max(np.abs(b - near))))

    for end, bad in (("last", end_bad_last), ("first", end_bad_first)):
        if bad is None:
            continue
        L = reached[-1] if end == "last" else reached[0]
        step = -1 if end == "last" else 1
        eL = math.radians(float(e_deg[L]))
        if not bad(np.asarray(qs[L], float), eL):
            rep[end] = "clear"
            continue
        c0 = float(chosen[L])
        order = sorted(set(sp_all) | {c0}, key=lambda s: abs(_ang(s - c0)))
        tried, done = 0, None
        tr_ = _dec.Trial("reach.end_spin")
        for s in order:
            for bi_, qb in enumerate(branches(pose(L, s), np.asarray(qs[L], float))):
                tried += 1
                tr_.next("s{:+.0f}b{}".format(math.degrees(_ang(s - c0)), bi_))
                if bad(qb, eL) or sample_bad(qb, eL, L):
                    continue
                new = {L: (qb, s)}
                cur, cs, k, ok = qb, s, L + step, False
                while 0 <= k < n and abs(k - L) <= walk_max:
                    if not oks[k]:
                        break
                    if float(np.max(np.abs(cur - np.asarray(qs[k], float)))) <= lim:
                        ok = True                       # the step's own posture is one joint step away
                        break
                    d = _ang(float(chosen[k]) - cs)
                    cs = cs + max(-spin_step, min(spin_step, d))
                    qk, okk = robot.solve_pose(pose(k, cs), cur)
                    qk = np.asarray(qk, float)
                    ek = math.radians(float(e_deg[k]))
                    if not okk or float(np.max(np.abs(qk - cur))) > lim or np.any(qk < lo - 1e-9) or \
                            np.any(qk > hi + 1e-9) or sample_bad(qk, ek, k):
                        break
                    new[k] = (qk, cs)
                    cur, k = qk, k + step
                if not ok and not (0 <= k < n):
                    ok = False                           # walked through the whole step: not taken (another plan)
                if ok:
                    done = new
                    break
            if done is not None:
                break
        tr_.finish(done is not None)
        rep[end + "_tried"] = tried
        if done is None:
            rep[end] = "not found"
            continue
        for k, (qk, s) in done.items():
            qs[k] = qk
            chosen[k] = s
        rep[end] = "fixed"
        rep[end + "_samples"] = len(done)
        rep["changed"] += sorted(done)
    return rep


# ---------------------------------------------------------------- end-of-cut tilt, then trim (owner, 2026-12-02)
# Where clear_step_ends finds no spin or posture that clears an end (setups 5 and 1: the spindle body truly 4 to 5 mm
# from the stone against a 10 mm clearance), the end is TILTED: the tool axis of the end sample turns about the tool
# tip (the contact point stays where it is: lead along the feed, lean across it, and between), up to the station's
# end_tilt_max_deg, and the tilt walks back into the step by at most END_TILT_STEP_DEG per sample, every sample within
# the step's joint step limit and passing the checks of a sample of the step (the cell, the robot's links against the
# stone) and, at a cut, the tool bodies against the stone (O71); the end then passes the link check itself. No value
# in code: a station without end_tilt_max_deg tilts nothing. Where tilting fails or is off, the end is TRIMMED: the
# fewest end samples are dropped so that the new end passes the link check; the cut samples dropped are left out with
# the cause trimmed_near_miss (studio.causes) and counted with an estimate of the stone they leave, so the roughing
# record and the rest machining see them. No clearance is loosened; a trimmed sample is never posted.
END_TILT_STEP_DEG = 1.0       # tilt tried in steps of this; walked back into the step by at most this per sample
END_TILT_DIRS = (0.0, 180.0, 90.0, 270.0, 45.0, 135.0, 225.0, 315.0)   # deg about the axis from the lead direction


def end_tilt_max(station) -> Optional[float]:
    """The station's end_tilt_max_deg (deg, the largest tilt of the tool axis at a step's end), or None (not set:
    no tilt). Raises ValueError on a value that is not a number from 0 to under 90."""
    v = getattr(station, "end_tilt_max_deg", None)
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ValueError("end_tilt_max_deg: {!r} is not a number of degrees".format(v))
    v = float(v)
    if not (0.0 <= v < 90.0):
        raise ValueError("end_tilt_max_deg: {} deg (must be from 0 to under 90)".format(v))
    return v


def _rot(n, t):
    """Rotation matrix by t (rad) about the unit vector n."""
    n = np.asarray(n, float)
    K = np.array([[0.0, -n[2], n[1]], [n[2], 0.0, -n[0]], [-n[1], n[0], 0.0]])
    return np.eye(3) + math.sin(t) * K + (1.0 - math.cos(t)) * (K @ K)


def _with_axis(m, a):
    return (m[0], m[1], [float(v) for v in a]) + tuple(m[3:])


def tilt_step_ends(robot, moves, qs, oks, chosen, e_deg, yaw0: float, work, F, lim: float, ends, end_bad_last,
                   end_bad_first, sample_bad, tilt_max_deg, cut_bad=None, step_deg: float = END_TILT_STEP_DEG,
                   dirs=END_TILT_DIRS, walk_max: int = END_WALK_MAX, within_step: bool = False,
                   cut=("feed", "plunge")) -> dict:
    """Tilt the tool axis at the ends named in `ends` ("last", "first"; module text), in place on moves (the axis of
    a tilted sample) and qs. The tilt is tried from step_deg up to tilt_max_deg in steps of step_deg, at each in the
    directions `dirs` (deg about the end's tool axis from the lead direction: the feed direction at the end). A tilt
    is taken when the end sample (same tip, same spin) solves, passes the link check (end_bad_last / end_bad_first,
    as clear_step_ends), sample_bad(q, e_rad, k) and, at a cut, cut_bad(q, e_rad, k) (None = not asked), and
    the samples towards the inside of the step, the tilt less by step_deg per sample, solve within the joint step
    `lim` of the one before and pass the same sample checks until the tilt is 0 and the step's own posture there is
    within `lim`. tilt_max_deg None or 0: nothing tilted. Returns {"<end>": "tilted" | "not found" | "off",
    "<end>_tilt_deg", "<end>_tilt_dir_deg", "<end>_tilt_samples", "<end>_tilt_tried", "changed": [indexes]}."""
    rep: dict = {"changed": []}
    n = len(qs)
    reached = [k for k in range(n) if oks[k]]
    if not reached or chosen is None or len(chosen) != n:
        return rep
    if not tilt_max_deg or tilt_max_deg <= 0:
        for end in ends:
            rep[end] = "off"
        return rep
    Fr, wk = _frames(work, F, yaw0)
    lo, hi = np.asarray(robot.lower, float), np.asarray(robot.upper, float)
    if within_step:
        R = np.asarray([qs[k] for k in reached], float)
        lo, hi = np.maximum(lo, R.min(axis=0)), np.minimum(hi, R.max(axis=0))
    nst = int(math.floor(float(tilt_max_deg) / step_deg + 1e-9))
    tilts = [step_deg * (i + 1) for i in range(nst)]
    if tilts and tilts[-1] < float(tilt_max_deg) - 1e-9:
        tilts.append(float(tilt_max_deg))

    def axis_of(k):
        a = np.asarray(moves[k][2] if len(moves[k]) > 2 else [0.0, 0.0, 1.0], float)
        return a / np.linalg.norm(a)

    def try_sample(k, nrot, t, near):
        """(q, move) of sample k tilted by t about nrot, solved near `near`, or None when a check fails."""
        a = _rot(nrot, math.radians(t)) @ axis_of(k)
        m = _with_axis(moves[k], a)
        qk, okk = robot.solve_pose(_pose_of(m, e_deg[k], yaw0, Fr, wk, chosen[k]), near)
        qk = np.asarray(qk, float)
        ek = math.radians(float(e_deg[k]))
        if not okk or np.any(qk < lo - 1e-9) or np.any(qk > hi + 1e-9) or sample_bad(qk, ek, k):
            return None
        if moves[k][0] in cut and cut_bad is not None and cut_bad(qk, ek, k):
            return None
        return qk, m

    for end in ends:
        bad = end_bad_last if end == "last" else end_bad_first
        if bad is None:
            continue
        L = reached[-1] if end == "last" else reached[0]
        step = -1 if end == "last" else 1
        aL = axis_of(L)
        nb = L + step if 0 <= L + step < n else L - step       # the lead direction: the feed at the end
        lead = np.asarray(moves[L][1], float) - np.asarray(moves[nb][1], float) if 0 <= nb < n else np.zeros(3)
        lead = lead if end == "last" else -lead                 # the feed direction at both ends
        lead = lead - (lead @ aL) * aL
        if float(np.linalg.norm(lead)) < 1e-9:
            ref = np.array([1.0, 0.0, 0.0]) if abs(aL[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
            lead = ref - (ref @ aL) * aL
        lead /= np.linalg.norm(lead)
        side = np.cross(aL, lead)
        eL = math.radians(float(e_deg[L]))
        tried, done = 0, None
        tr_ = _dec.Trial("reach.end_tilt")
        for t in tilts:
            for phi in dirs:
                p = math.radians(phi)
                u = math.cos(p) * lead + math.sin(p) * side       # the axis leans towards u
                nrot = np.cross(aL, u)                            # rotation about nrot turns aL towards u
                tried += 1
                tr_.next("t{:g}p{:g}".format(t, phi))
                got = try_sample(L, nrot, t, np.asarray(qs[L], float))
                if got is None or bad(got[0], eL):
                    continue
                new = {L: got}
                cur, k, j, ok = got[0], L + step, 1, False
                while 0 <= k < n and abs(k - L) <= walk_max and oks[k]:
                    tk = max(t - j * step_deg, 0.0)
                    if tk <= 1e-9:
                        ok = float(np.max(np.abs(cur - np.asarray(qs[k], float)))) <= lim
                        break
                    g = try_sample(k, nrot, tk, cur)
                    if g is None or float(np.max(np.abs(g[0] - cur))) > lim:
                        break
                    new[k] = g
                    cur, k, j = g[0], k + step, j + 1
                if ok:
                    done = (t, phi, new)
                    break
            if done is not None:
                break
        tr_.finish(done is not None)
        rep[end + "_tilt_tried"] = tried
        if done is None:
            rep[end] = "not found"
            continue
        t, phi, new = done
        for k, (qk, m) in new.items():
            qs[k] = qk
            moves[k] = m
        rep[end] = "tilted"
        rep[end + "_tilt_deg"] = float(t)
        rep[end + "_tilt_dir_deg"] = float(phi)
        rep[end + "_tilt_samples"] = len(new)
        rep["changed"] += sorted(new)
    return rep


def trim_step_ends(qs, oks, e_deg, ends, end_bad_last, end_bad_first) -> dict:
    """The fewest end samples to drop so that the new end passes the link check (module text): {"lo": first sample
    kept, "hi": one past the last kept, "<end>": "trimmed" | "not found", "<end>_samples": samples dropped}. A new
    end is a reached sample whose posture passes the check (end_bad_last: link start against the stone after the
    setup; end_bad_first: link goal against the stone before it). "not found": no reached sample passes; that end
    is kept as it was (its link is then refused and typed). Nothing is changed in place."""
    n = len(qs)
    rep: dict = {"lo": 0, "hi": n}
    reached = [k for k in range(n) if oks[k]]
    if not reached:
        return rep
    lo, hi = 0, n
    if "first" in ends and end_bad_first is not None:
        new = next((k for k in reached[1:] if not end_bad_first(np.asarray(qs[k], float),
                                                                math.radians(float(e_deg[k])))), None)
        if new is None:
            rep["first"] = "not found"
        else:
            lo = new
            rep["first"], rep["first_samples"] = "trimmed", new
    if "last" in ends and end_bad_last is not None:
        new = next((k for k in reversed(reached[:-1]) if k >= lo and not end_bad_last(
            np.asarray(qs[k], float), math.radians(float(e_deg[k])))), None)
        if new is None:
            rep["last"] = "not found"
        else:
            hi = new + 1
            rep["last"], rep["last_samples"] = "trimmed", n - hi
    rep["lo"], rep["hi"] = lo, hi
    return rep


def stone_left_mm3(gb, ga, tips, axes, radius: float, flute: float) -> float:
    """An estimate (mm3) of the stone that cuts at `tips` (part frame, tool axes `axes`) would remove: the stock
    model's nodes that are stone before the setup (gb.model) and not after it (ga.model) within the cutting part
    (radius, flute) of any of them, one cell cube each. A count of the voxel model, not a swept volume."""
    mb, ma = gb.model, ga.model
    if tuple(mb.shape) != tuple(ma.shape) or not len(tips):
        return 0.0
    from . import stock_guard as SG
    if SG.READS is not None:            # whole-setup reuse: both node sets are read here (compared whole)
        SG._read_other(mb)
        SG._read_other(ma)
    gone = mb.stone & ~ma.stone
    hit = np.zeros(gone.shape, bool)
    c = mb.cell
    for p, a in zip(np.atleast_2d(tips), np.atleast_2d(axes)):
        a = np.asarray(a, float) / np.linalg.norm(a)
        q = np.asarray(p, float)
        r = float(radius) + c
        lo_ = np.floor((np.minimum(q, q + a * flute) - r - mb.origin) / c).astype(int)
        hi_ = np.ceil((np.maximum(q, q + a * flute) + r - mb.origin) / c).astype(int) + 1
        lo_, hi_ = np.maximum(lo_, 0), np.minimum(hi_, mb.shape)
        if np.any(hi_ <= lo_):
            continue
        ix = [np.arange(lo_[d], hi_[d]) for d in range(3)]
        X, Y, Z = np.meshgrid(*ix, indexing="ij")
        P = np.stack([X, Y, Z], -1) * c + mb.origin - q
        t = np.clip(P @ a, 0.0, float(flute))
        d = np.linalg.norm(P - t[..., None] * a, axis=-1)
        sub = hit[lo_[0]:hi_[0], lo_[1]:hi_[1], lo_[2]:hi_[2]]
        sub |= d <= float(radius)
    return float((hit & gone).sum()) * c ** 3


def end_gap_text(guard, q, e_rad: float) -> str:
    """Why an end posture fails its link check, as text: the tool body with the least gap to the stone and that gap
    against its clearance, or the cutting part, or a robot link."""
    try:
        tips, axes = guard._part_poses_many(guard.robot.tcp_many(np.asarray(q, float)[None]),
                                            np.array([float(e_rad)]))
        m, k = guard.body_margins(tips, axes)
        if not (m[0] >= 0) and int(k[0]) >= 0:
            k = int(k[0])
            need = float(guard._body_need()[k])
            return "{} {:.1f} mm from the stone against its {:g} mm clearance".format(
                guard.stack[k][0], float(m[0]) + need, need)
        if hasattr(guard, "cutter_margins") and not (guard.cutter_margins(tips, axes)[0] >= 0):
            return "the cutting part under its {:g} mm clearance from the stone".format(guard.cut_clearance)
        return "a robot link under its clearance from the stone"
    except Exception as e:  # noqa: BLE001 - the text only; the checks themselves decide
        return "gap not read: {}".format(e)


def rough_cut_bad(ga):
    """cut_bad of tilt_step_ends for a roughing step: the rigid tool bodies (not the cutting part) against the stone
    after the setup with their clearances, the O71 check of a cut sample (rough_end_check)."""
    def bad(q, e, k):
        tips, axes = ga._part_poses_many(ga.robot.tcp_many(np.asarray(q, float)[None]), np.array([float(e)]))
        return not (ga.gaps_at(tips, axes)[0][0] >= 0)
    return bad


def rough_sample_bad(backend, ga, kinds=None, cut=("feed", "plunge")):
    """sample_bad of clear_step_ends for a roughing step: the cell (backend) at the sample, and the robot's links
    against the stone after the setup with the arm clearance (the O71 check of a cut sample, rough_end_check). The
    tool bodies and the cutting part are coaxial with the tool axis: a spin or another IK branch of the same TCP
    pose does not move them, so a re-solved sample keeps them where the step had them (rough_end_check and the
    link checks still read them)."""
    from .planner import collides

    def bad(q, e, k):
        q = np.asarray(q, float)
        if backend is not None and getattr(backend, "checks_collision", False) and collides(backend, q, e):
            return True
        return not (ga.arm_gaps(q[None], np.array([float(e)]))[0][0] >= 0)
    return bad


def rough_jump_marks(moves, qs, oks, jump_deg: float = ROUGH_CUT_JUMP_DEG) -> List[int]:
    """The indexes of the reached cut samples that rough_posted treats as not reached: a joint step over jump_deg
    from the sample before (the rule of studio.program add()). The one place of the rule: rough_posted and the cause
    bookkeeping of rough_cut_report ("joint_jump") both read it."""
    lim = math.radians(jump_deg)
    return [k for k in range(1, len(moves))
            if moves[k][0] in CUT_KINDS and bool(oks[k]) and
            float(np.max(np.abs(np.asarray(qs[k], float) - np.asarray(qs[k - 1], float)))) > lim]


def rough_posted(moves, qs, oks, jump_deg: float = ROUGH_CUT_JUMP_DEG) -> List[list]:
    """The cuts a planned statue step posts, as straight pieces [x0, y0, z0, x1, y1, z1] (tool tip, part frame, mm,
    rounded to 1e-6): every "feed" move whose two ends are reached and whose joints follow it (no joint step over
    jump_deg), and every reached end of a feed or plunge that no such move holds, as a piece of no length. Moves
    one after the other on one line are joined. `moves`, `qs`, `oks`: the plan's moves as posted (kind, tip, ...),
    their joints and whether each is reached (after the links are planned)."""
    n = len(moves)
    P = [np.asarray(m[1], float) for m in moves]
    oks = [bool(v) for v in oks]
    for k in rough_jump_marks(moves, qs, oks, jump_deg):   # a cut sample the joints reach only by a jump is not reached
        oks[k] = False                                     # (program add())
    out, in_piece = [], set()
    cur = None                      # [a, b, index of b]
    for k in range(1, n):
        if moves[k][0] != "feed" or not (oks[k - 1] and oks[k]):
            continue
        in_piece.update((k - 1, k))
        a, b = P[k - 1], P[k]
        if cur is not None and cur[2] == k - 1:
            u, v = cur[1] - cur[0], b - a
            if float(np.linalg.norm(np.cross(u, v))) <= 1e-9 * max(float(np.linalg.norm(u) * np.linalg.norm(v)),
                                                                   1e-12) and float(u @ v) > 0:
                cur[1], cur[2] = b, k
                continue
        if cur is not None:
            out.append(np.r_[cur[0], cur[1]])
        cur = [a, b, k]
    if cur is not None:
        out.append(np.r_[cur[0], cur[1]])
    for k in range(n):
        if moves[k][0] in CUT_KINDS and oks[k] and k not in in_piece:
            out.append(np.r_[P[k], P[k]])
    return [[round(float(v), 6) for v in row] for row in out]


def rough_cut_report(pl, entry_bad: bool = False, exit_bad: bool = False) -> dict:
    """What a planned roughing step (studio.program.ClPlan `pl`) posts of its cuts and what it does not, by position
    (part frame, mm), for the roughing record (studio.stock_guard.record_rough):

      "posted"  rough_posted of the plan: the pieces the stone model credits;
      "left"    the left-out cut samples, [x, y, z, cause] each (studio.causes; "link" for a run of cuts given up
                at an exit);
      "drop"    posted runs of cuts that hang on a move the plan does not post: a refused link, a non-cutting
                sample that is not reached and that no planned link replaces, the move into the step (entry_bad)
                or out of it (exit_bad). Per such move the shorter of the two runs of cuts it joins, as pieces.
                They stay posted in this plan and credited; tools/rough_close.py takes them out of the next one,
                with the cause "link"."""
    moves = list(getattr(pl, "rmoves", None) or [])
    out = {"posted": [], "left": [list(a) for a in (getattr(pl, "left_at", None) or [])], "drop": []}
    # the cut samples the plan does not post and that no left_at row names (2026-12-03, per-tool floors P1): their
    # typed cause, so the closure's floor file does not read "no cause recorded". Rows [x, y, z, cause, LEDGER_ROW];
    # a report only: which samples are posted is decided below as before (see inspect_mode.inspect_record).
    have = {tuple(round(float(v), 6) for v in a[:3]) for a in out["left"]}

    def ledger_row(xyz, cause):
        key = tuple(round(float(v), 6) for v in xyz[:3])
        if key not in have:
            have.add(key)
            out["left"].append(list(key) + [cause, LEDGER_ROW])
    for r in (getattr(pl, "beyond_reach", None) or {}).get("rows") or []:      # not planned: the tool cannot reach them
        ledger_row(r[:3], "beyond_tool_reach")
    if getattr(pl, "done", False) or not moves or len(getattr(pl, "qs", [])) != len(moves):
        return out
    qs, oks = list(pl.qs), [bool(v) for v in pl.oks]
    n = len(moves)
    iscut = [m[0] in CUT_KINDS for m in moves]
    out["posted"] = rough_posted(moves, qs, oks)
    for r in getattr(pl, "unreachable_at", None) or []:            # the O71 check's typed drops (rough_end_check)
        ledger_row(r[:3], str(r[3]))
    for k in rough_jump_marks(moves, qs, oks):                     # the joint-jump rule of rough_posted
        ledger_row(moves[k][1], "joint_jump")
    replaced = set()
    for s, g, _ in (getattr(pl, "spans", None) or []):
        replaced.update(range(int(s) + 1, int(g)))             # the inside of a planned link is the link's
    refused = {int(s) for s, _ in (getattr(pl, "bad_spans", None) or [])}

    def run_back(k):                                           # the run of cuts ending at k
        a = k
        while a - 1 >= 0 and iscut[a - 1]:
            a -= 1
        return (a, k)

    def run_fwd(k):
        b = k
        while b + 1 < n and iscut[b + 1]:
            b += 1
        return (k, b)
    cuts = [k for k in range(n) if iscut[k]]
    drops = []
    k = 0
    while k < n:
        if iscut[k]:
            k += 1
            continue
        a = k
        while k + 1 < n and not iscut[k + 1]:
            k += 1
        b = k
        k += 1
        if not (any(j in refused or (not oks[j] and j not in replaced) for j in range(a, b + 1))):
            continue
        before = run_back(a - 1) if a > 0 else None
        after = run_fwd(b + 1) if b + 1 < n else None
        if before is None or after is None:
            pick = before or after
        else:
            pick = before if before[1] - before[0] < after[1] - after[0] else after
        if pick is not None:
            drops.append(pick)
    if cuts and entry_bad:
        drops.append(run_fwd(cuts[0]))
    if cuts and exit_bad:
        drops.append(run_back(cuts[-1]))
    seen = set()
    for a, b in drops:
        if (a, b) in seen:
            continue
        seen.add((a, b))
        out["drop"] += rough_posted(moves[a:b + 1], qs[a:b + 1], oks[a:b + 1])
    return out


def rough_cover(row_cuts, R, pieces, tol: float = ROUGH_ON_ROW_MM, travel: bool = True) -> List[np.ndarray]:
    """Per level of a roughing setup's generated cut rows (statue.RoughResult.row_cuts), the row pixels a posted
    piece (rough_posted) passes: bool masks like the levels' own, True only at generated cut pixels.

    A pixel is covered when its centre lies on a piece at its level: one that runs along its row's line, or one
    that crosses the line at the centre or ends there (within tol). Two
    pixels side by side stay covered together only when one unbroken run of pieces holds both centres: the pixel
    at the end of a run that the next run does not reach is given up, so a run of covered pixels always stands for
    a tool that travelled from its first centre to its last (what statue.SweptBoxes takes a run to be). The same is
    kept across the levels whose swept heights meet: SweptBoxes joins the pixels of such levels row by row, so a
    pixel pair no single level travels is parted by giving one up.

    travel False: the plain cover (every generated cut pixel whose centre lies on a piece), with no pixel given
    up: which generated cuts the plan posts at all (tools/rough_close.py), not what may be credited."""
    g, rows, levels = row_cuts[0], int(row_cuts[1]), row_cuts[2]
    out = [np.zeros(np.asarray(m).shape, bool) for _, m in levels]
    if not levels or pieces is None or not len(pieces):
        return out
    c = float(g.cell)
    nx, nr = out[0].shape
    P = np.asarray(pieces, float).reshape(-1, 2, 3)
    P = P[np.isfinite(P).all(axis=(1, 2))] @ np.asarray(R, float).T      # a value that is not a number covers nothing
    if not len(P):
        return out
    # a one-pixel run is often cut by a move that runs across the rows: the two ends of every piece are reached
    # tips too, and so is every point where a piece at one height crosses a row's line (a straight posted move
    # passes it; the simplification may have taken the point itself out of the path)
    extra = [np.repeat(P[:, :1], 2, axis=1), np.repeat(P[:, 1:], 2, axis=1)]
    dy = P[:, 1, 1] - P[:, 0, 1]
    for k in np.nonzero((np.abs(dy) > tol) & (np.abs(P[:, 1, 2] - P[:, 0, 2]) <= tol))[0]:
        a, b_ = P[k, 0], P[k, 1]
        r0, r1 = sorted(((a[1] - g.lo[1]) / (rows * c), (b_[1] - g.lo[1]) / (rows * c)))
        rr_ = np.arange(int(math.ceil(r0 - 1e-9)), int(math.floor(r1 + 1e-9)) + 1)
        if len(rr_):
            t = (g.lo[1] + rr_ * rows * c - a[1]) / dy[k]
            X = a[None, :] + (b_ - a)[None, :] * np.clip(t, 0.0, 1.0)[:, None]
            extra.append(np.repeat(X[:, None, :], 2, axis=1))
    P = np.concatenate([P] + extra)
    zs = np.array([float(z) for z, _ in levels])
    lev = np.argmin(np.abs(P[:, 0, 2][:, None] - zs[None, :]), axis=1)
    row = np.rint((P[:, 0, 1] - g.lo[1]) / (rows * c)).astype(np.int64)
    on = (np.abs(zs[lev] - P[:, 0, 2]) <= tol) & (np.abs(P[:, 1, 2] - P[:, 0, 2]) <= tol) & \
        (np.abs(P[:, 1, 1] - P[:, 0, 1]) <= tol) & (row >= 0) & (row < nr) & \
        (np.abs(g.lo[1] + row * rows * c - P[:, 0, 1]) <= tol)
    xa, xb = np.minimum(P[:, 0, 0], P[:, 1, 0]), np.maximum(P[:, 0, 0], P[:, 1, 0])
    groups: Dict[tuple, list] = {}
    for k in np.nonzero(on)[0]:
        groups.setdefault((int(lev[k]), int(row[k])), []).append((float(xa[k]), float(xb[k])))
    for (lv, r), iv in groups.items():
        iv.sort()
        runs = [list(iv[0])]
        for a, b in iv[1:]:
            if a <= runs[-1][1] + tol:
                runs[-1][1] = max(runs[-1][1], b)
            else:
                runs.append([a, b])
        last = -2                                   # the last pixel covered on this row so far
        for a, b in runs:
            i0 = int(math.ceil((a - tol - g.lo[0]) / c))
            i1 = int(math.floor((b + tol - g.lo[0]) / c))
            i0 = max(i0, 0, last + (2 if travel else 1))   # a pixel between two runs that do not meet: uncovered
            i1 = min(i1, nx - 1)
            if i1 >= i0:
                out[lv][i0:i1 + 1, r] = True
                last = i1
    for k, (_, m) in enumerate(levels):
        out[k] &= np.asarray(m, bool)
    if not travel:
        return out
    # across levels whose swept heights meet (statue.SweptBoxes joins their pixels in a row)
    lo_z, hi_z = zs + float(row_cuts[5] or 0.0), zs + float(row_cuts[4])
    b = np.unique(np.round(np.r_[lo_z, hi_z], 6))
    sets = {tuple(int(k) for k in np.nonzero((lo_z <= b[t] + 1e-6) & (hi_z >= b[t + 1] - 1e-6))[0])
            for t in range(len(b) - 1)}                # the levels SweptBoxes joins, per height interval
    changed = True
    while changed:
        changed = False
        for grp in sets:
            if len(grp) < 2:
                continue
            U = np.zeros((nx, nr), bool)
            A = np.zeros((nx - 1, nr), bool)
            for k in grp:
                U |= out[k]
                A |= out[k][:-1] & out[k][1:]
            bad = U[:-1] & U[1:] & ~A
            if bad.any():
                for k in grp:
                    out[k][:-1][bad] = False
                changed = True
    return out


def rough_credit(result, pieces, tol: float = ROUGH_ON_ROW_MM):
    """(setup frame R, statue.SweptBoxes) of the posted part of one roughing setup's cut rows: the boxes inside the
    volume the tool's flutes sweep along the posted cuts `pieces` (rough_posted) and nothing else. None when no cut
    of the setup is posted or the cutter gives no boxes. `result`: the setup's statue.RoughResult."""
    rc = getattr(result, "row_cuts", None)
    if rc is None or rc[5] is None or pieces is None or not len(pieces):
        return None
    g, rows, levels, rho, flute, lift = rc
    R = np.asarray(result.setup.frame, float)
    full = []
    for (z, _), cv in zip(levels, rough_cover(rc, R, pieces, tol)):
        if cv.any():
            M = np.zeros(g.shape, bool)
            M[:, ::rows] = cv
            full.append((z, M))
    if not full:
        return None
    boxes = S.SweptBoxes(g, rows, full, rho, flute, lift)
    return (R.copy(), boxes) if boxes.ok else None


# ---------------------------------------------------------------- finishing-type steps
_MODEL_KEYS = ("table_radius", "table_height", "field_cell", "field_max")


def _model_of_args(p) -> tuple:
    return (float(p.get("table_radius", 0.0) or 0.0), float(p.get("table_height", 40.0)),
            float(p.get("field_cell", 4.0) or 4.0), float(p.get("field_max", 90.0) or 90.0),
            float(p.get("query_h", 0.0) or 0.0))


def _model_of(tris, p):
    return _model(tris, *_model_of_args(p))


def _passes(kind, tris, tool, p):
    """Passes of a finishing-type step (cached on the step's geometric parameters)."""
    mkey, model = _model_of(tris, p)
    cutter = _cutter(tool, p)
    geo = {k: v for k, v in p.items() if k not in ("table", "table_deg", "sector_deg", "feed", "rpm", "spins",
                                                    "tolerance", "e1_rate", "e1_min", "e1_max", "clearance", "facing_offset")}
    k = _key("passes", kind, mkey, geo, getattr(tool, "id", ""), float(tool.diameter))

    def run():
        mask = _region_mask(model, p.get("region", ""))
        if kind == "statue_finish5":
            fam = tuple(f.strip() for f in str(p.get("families", "contour,raster")).split(",") if f.strip())
            res = S.finish_passes(model, cutter, float(p.get("stepover", 4.0)), float(p.get("step", 2.0)),
                                  float(p.get("threshold_deg", 45.0)), float(p.get("allowance", 0.0)),
                                  float(p.get("up_bias", 0.3)), float(p.get("max_angle_deg", 75.0)),
                                  float(p.get("tilt_max_deg", 110.0)), float(p.get("axis_rate", 2.0)),
                                  int(p.get("smooth", 7)), fam, mask, float(p.get("margin", 1.0)),
                                  min_points=int(p.get("min_points", 2)), **_scallop_args(p))
            return res.passes, res.report()
        if kind == "statue_rest":
            chain = _previous(p)
            prev = float(p.get("previous_radius", 0.0) or 0.0)
            if prev <= 0 and chain:
                prev = min(float(e["tool"]["diameter"]) for e in chain) / 2
            if prev <= 0:
                raise ValueError("statue_rest needs previous_radius (mm, the ball the finishing used) or previous")
            rep = {}
            if chain:          # what the earlier tools left (their ball envelopes), not the concave-radius map
                tol = _leftover_tol(p)
                gap = _leftover_gap(tris, chain, p)
                left = gap > tol
                faces = S.grow_faces(model.F, left, int(p.get("rings", 2)))
                inreg = left if mask is None else (left & mask)          # this step's region (a height band)
                rep.update(rest_from="leftover of " + "+".join(dict.fromkeys(str(e["tool"]["id"]) for e in chain)),
                           leftover_tol_mm=tol, left_before_cm2=round(float(model.FA[inreg].sum()) / 100, 1))
            else:
                faces = S.rest_faces(model, prev, cutter.r, int(p.get("rings", 2)))
                rep["rest_from"] = "concave-radius map"
            if mask is not None:
                faces &= mask
            passes = []
            rep.update(rest_faces=int(faces.sum()), rest_area_cm2=round(float(model.FA[faces].sum()) / 100, 1))
            mode = str(p.get("mode", "both"))
            if mode in ("rest", "both") and faces.any():
                res = S.finish_passes(model, cutter, float(p.get("stepover", 1.0)), float(p.get("step", 1.0)),
                                      float(p.get("threshold_deg", 45.0)), float(p.get("allowance", 0.0)),
                                      float(p.get("up_bias", 0.3)), float(p.get("max_angle_deg", 75.0)),
                                      float(p.get("tilt_max_deg", 110.0)), float(p.get("axis_rate", 3.0)),
                                      int(p.get("smooth", 5)), ("contour", "raster"), faces,
                                      float(p.get("margin", 1.0)), min_points=int(p.get("min_points", 2)),
                                      **_scallop_args(p))
                passes += res.passes
                rep.update({"rest_" + kk: v for kk, v in res.report().items()})
            if mode in ("pencil", "both"):
                pm = faces if chain else mask              # pencil lines only where the earlier tools left stone
                lines = S.feature_lines(model.V, model.F, model.VN, 1.0 / max(prev, 1e-6),
                                        float(p.get("min_length", 6.0)),
                                        None if pm is None else _vertex_mask(model, pm))
                pcs = S.ChordStats()
                pp = S.pencil_passes(model, cutter, [l for l in lines if l.kind == "valley"],
                                     float(p.get("step", 1.0)), float(p.get("allowance", 0.0)),
                                     float(p.get("margin", 1.0)), tilt_max_deg=float(p.get("tilt_max_deg", 110.0)),
                                     chord_tol=0.5 * _chord_tol(p), stats=pcs)
                passes += pp
                rep["pencil_passes"] = len(pp)
                if _chord_tol(p) > 0:
                    rep.update({"pencil_" + kk: v for kk, v in pcs.report(0.5 * _chord_tol(p)).items()})
                rep["pencil_length_m"] = round(sum(float(np.linalg.norm(np.diff(q.tips, axis=0), axis=1).sum())
                                                   for q in pp) / 1000, 3)
            if chain:          # still left after this tool too (its generated passes; reach losses are not known)
                gap2 = np.minimum(gap, S.envelope_gap(model.FC, model.FN, S.passes_envelope(passes, cutter.r),
                                                      cutter.r, LEFTOVER_REACH, "normal"))
                after = (gap2 > tol) if mask is None else ((gap2 > tol) & mask)
                rep["left_after_cm2"] = round(float(model.FA[after].sum()) / 100, 1)
                if _reference_path(p):
                    # the same two areas measured on the reference mesh (the part as scanned): these are the
                    # figures; the planning-mesh ones are kept beside them
                    t_ref = time.perf_counter()
                    rm = _check_model(tris, p)
                    rmask = _region_mask(rm, p.get("region", ""))
                    rgap = _leftover_gap(tris, chain, p, on=rm)
                    rgap2 = np.minimum(rgap, S.envelope_gap(rm.FC, rm.FN, S.passes_envelope(passes, cutter.r),
                                                            cutter.r, LEFTOVER_REACH, "normal"))
                    b_ = (rgap > tol) if rmask is None else ((rgap > tol) & rmask)
                    a_ = (rgap2 > tol) if rmask is None else ((rgap2 > tol) & rmask)
                    rep.update(plan_left_before_cm2=rep["left_before_cm2"], plan_left_after_cm2=rep["left_after_cm2"],
                               left_before_cm2=round(float(rm.FA[b_].sum()) / 100, 1),
                               left_after_cm2=round(float(rm.FA[a_].sum()) / 100, 1), leftover_on="reference",
                               reference_faces=int(len(rm.F)),
                               reference_leftover_s=round(time.perf_counter() - t_ref, 1))
            return passes, rep
        if kind == "statue_trace":
            chain = _previous(p)
            tm = mask
            if chain:          # only the valleys where the ball ladder left stone
                left = S.grow_faces(model.F, _leftover_gap(tris, chain, p) > _leftover_tol(p), int(p.get("rings", 2)))
                tm = left if mask is None else (left & mask)
            lines = S.feature_lines(model.V, model.F, model.VN, float(p.get("min_curvature", 0.3)),
                                    float(p.get("min_length", 6.0)),
                                    None if tm is None else _vertex_mask(model, tm))
            res = S.trace_passes(model, cutter, lines, float(p.get("step", 1.0)),
                                 float(p.get("previous_radius", 0.0) or 0.0), float(p.get("margin", 1.0)),
                                 tilt_max_deg=float(p.get("tilt_max_deg", 110.0)))
            rep = res.report()
            tp = res.passes
            if cutter.kind == "cone" and str(p.get("gouge_lift", "1")).lower() not in ("0", "false", "no", "off"):
                # no V cut into the part beyond the link guard's tolerance: refused samples rise along their axis
                tp, grep = trace_gouge_lift(_check_model(tris, p), cutter, tp)
                rep.update(grep)
            return tp, rep
        raise ValueError(kind)
    # the file key also holds what the process cache takes for granted within one run: the cutter's whole
    # geometry and the reference file's size and time
    ks = _key(k, _cutter_data(cutter), _file_stamp(_reference_path(p)))
    passes, rep = _cached(k, lambda: _shared(ks, run, _dump_passes, _load_passes))
    REPORTS.setdefault("_plan", {})[kind] = rep
    return passes


def _scallop_args(p):
    """finish_passes keywords of a step's cusp target (statue.scallop_stepover) and chord tolerance."""
    return {"scallop": float(p.get("scallop", 0.0) or 0.0),
            "curvature_aware": str(p.get("curvature_aware", "")).lower() in ("1", "true", "yes"),
            "min_stepover": float(p.get("min_stepover", 0.0) or 0.0), "chord_tol": 0.5 * _chord_tol(p)}


def _chord_tol(p) -> float:
    """The step's chord tolerance (mm); absent = statue.CHORD_TOL, 0 = off. The passes are refined to half of it
    (statue.refine_chords); studio.program simplifies the posted path within the other half (ball centre)."""
    v = p.get("chord_tol", None)
    return S.CHORD_TOL if v is None or str(v).strip() == "" else float(v)


LEFTOVER_REACH = 4.0      # mm beyond the ball radius the leftover search looks for a ball (more counts as left)


def _leftover_tol(p) -> float:
    """Leftover (mm) above which a face counts as not finished: leftover_tol, else the step's scallop, else 1 mm."""
    return float(p.get("leftover_tol", 0.0) or 0.0) or float(p.get("scallop", 0.0) or 0.0) or 1.0


TOOL_SPEC_KEYS = ("id", "kind", "diameter", "flute_length", "shank_diameter", "stickout", "corner_radius",
                  "taper_angle", "tip_angle", "tip_diameter")


def tool_spec(tool) -> dict:
    """The geometry of a library tool as a plain dict (the kind by name), for a step's `previous` list."""
    out = {}
    for k in TOOL_SPEC_KEYS:
        v = getattr(tool, k, 0.0)
        out[k] = str(v).split(".")[-1] if k == "kind" else str(v) if k == "id" else float(v or 0.0)
    return out


def _spec_tool(d):
    from types import SimpleNamespace
    return SimpleNamespace(**{k: d.get(k, 0.0) for k in TOOL_SPEC_KEYS})


def _previous(p) -> list:
    """The step's `previous` parameter: the earlier finishing-type steps whose leftover drives this one, a JSON list
    (text) of {"kind", "tool": tool_spec(...), "params"} in cutting order."""
    v = p.get("previous", "")
    if isinstance(v, str):
        v = json.loads(v) if v.strip() else []
    return list(v or [])


def _leftover_gap(tris, chain, p, on=None) -> np.ndarray:
    """Per face of the part: the stone every earlier tool's ball left above it along its normal
    (statue.envelope_gap, metric "normal"; the generated passes, centres densified to a quarter radius). Generated,
    not posted: cuts the planner drops later (reach, collisions) count as cut here. Cached. `on`: another model
    whose faces are measured instead (the reference mesh; the passes are the planning mesh's)."""
    mkey, model = _model_of(tris, p)
    if on is not None:
        mkey, model = _key("on", mkey, _reference_path(p), len(on.F)), on
    k = _key("leftover", mkey, chain)

    def run():
        gap = np.full(len(model.F), np.inf)
        for e in chain:
            tool = _spec_tool(e["tool"])
            ep = _with_defaults(e["kind"], dict(e.get("params", {})))
            for key in _MODEL_KEYS:                       # one model: the leftover is measured on this part
                if key in p:
                    ep[key] = p[key]
            if _reference_path(p):                        # and one reference: the earlier step's own plan (cached)
                ep["reference"] = p["reference"]
            passes = _passes(e["kind"], tris, tool, ep)
            r = S.cutter_from_tool(tool, None).r            # the ball radius only
            gap = np.minimum(gap, S.envelope_gap(model.FC, model.FN, S.passes_envelope(passes, r), r,
                                                 LEFTOVER_REACH, "normal"))
        return gap
    ks = _key(k, _model_args(*_model_of_args(p)), _file_stamp(_reference_path(p)), len(model.F))
    return _cached(k, lambda: _shared(ks, run, lambda g: {"gap": np.asarray(g, float)}, lambda z: z["gap"].copy()))


def _vertex_mask(model, face_mask):
    vm = np.zeros(len(model.V), bool)
    vm[model.F[face_mask].ravel()] = True
    return vm


def _with_defaults(kind, p):
    """The step's parameters over the catalogue defaults (the cache key is the same from the studio and a script)."""
    from . import catalog
    spec = catalog.BY_ID.get(kind)
    return dict(catalog.default_params(spec), **p) if spec is not None else dict(p)


def _finishing(kind, tris, tool, p):
    t0 = time.perf_counter()
    p = _with_defaults(kind, p)
    passes = _passes(kind, tris, tool, p)
    _, model = _model_of(tris, p)
    cutter = _cutter(tool, p)
    # no cut with the flutes above the ball in the part beyond the chord tolerance (statue.split_flute_contacts)
    passes, frep = S.split_flute_contacts(model, cutter, passes, _chord_tol(p) or S.CHORD_TOL)
    moves, info = table_moves(model, cutter, passes, str(p.get("table", "index")), float(p.get("table_deg", 0.0)),
                              float(p.get("sector_deg", 360.0)), float(p.get("facing_deg", 180.0)),
                              float(p.get("e1_rate", 1.0)), float(p.get("e1_min", -360.0)),
                              float(p.get("e1_max", 360.0)), float(p.get("clearance", 15.0)),
                              float(p.get("margin", 1.0)), float(p.get("facing_offset", 0.0) or 0.0))
    if kind == "statue_trace":       # a V tool leaves a cut that ends with its tip in the part along its axis
        moves, lrep = lead_outs(_check_model(tris, p), cutter, moves)
        info = dict(info, **lrep)
    rep = dict(REPORTS.get("_plan", {}).get(kind, {}), **info, **frep, moves=len(moves),
               plan_s=round(time.perf_counter() - t0, 1))
    where = "e1" if p.get("table") == "e1" else "{:g}".format(float(p.get("table_deg", 0.0)))
    if str(p.get("region") or "").strip():
        where += " z " + str(p["region"]).strip()          # one report per height band or region
    if kind == "statue_rest":
        where += " " + str(getattr(tool, "id", ""))        # one report per ladder rung (each tool)
    REPORTS["{}[{}]".format(kind, where)] = rep
    _LAST_STEP["key"] = "{}[{}]".format(kind, where)       # solve_e1_cl adds the cuts it left out
    off = cutter.centre_offset()
    ref = _model_ref(tris, p)                               # plain data only: carried from a worker (sidestate)
    if _reference_path(p):                                  # the verdicts are for the part as scanned
        ref = dict(ref, reference=str(Path(_reference_path(p)).resolve()))
        # a new entry, not a change of the stored dict: a worker's report reaches the parent as it was assigned
        REPORTS["{}[{}]".format(kind, where)] = rep = dict(rep, checks_on="reference")
    _LAST_STEP["chord"] = None if off <= 0 else dict(      # solve_e1_cl checks the posted moves against it
        ref, off=off, r=cutter.r + float(p.get("allowance", 0.0) or 0.0), tol=_chord_tol(p) or S.CHORD_TOL)
    _LAST_STEP["guard"] = dict(ref, cutter=_cutter_data(cutter))   # studio.program guards this step's links
    return moves


RUNG_PASS_OVERHEAD_S = 2.0   # s per pass of a ladder rung beyond its feed length: retract, link, approach, plunge
#                              (the fast loop of 2026-11-16: TB2L 8,816 s for 27.3 m at 300 mm/min and 2,671 passes,
#                              1.25 s per pass beyond the feed time; 2 s keeps the estimate on the slow side)


def rung_value(tris, tool, kind: str = "statue_rest", **params) -> dict:
    """What a ladder rung is worth before it is planned on the robot: the finished area it adds (cm2: the area the
    earlier tools left above the leftover limit, minus what is still left after this tool's generated passes; both
    from the rung's own planner report, left_before_cm2 and left_after_cm2) and its machining time (h: the feed
    length of its passes at the step feed plus RUNG_PASS_OVERHEAD_S per pass), and the gain per hour. Generated,
    not posted: cuts the robot cannot follow later count as cut. Needs the step's `previous` chain (the leftover)."""
    p = _with_defaults(kind, dict(params))
    passes = _passes(kind, tris, tool, p)
    rep = dict(REPORTS.get("_plan", {}).get(kind, {}))
    before, after = rep.get("left_before_cm2"), rep.get("left_after_cm2")
    if before is None or after is None:
        raise ValueError("rung_value needs a statue_rest step with a previous chain (its leftover)")
    feed = float(p.get("feed", 0.0) or 0.0) or float(getattr(tool, "feed", 0.0) or 0.0)
    if feed <= 0:
        raise ValueError("rung_value needs the step's feed (mm/min)")
    L = sum(float(np.linalg.norm(np.diff(q.tips, axis=0), axis=1).sum()) for q in passes if len(q.tips) > 1)
    hours = (L / feed / 60.0) + len(passes) * RUNG_PASS_OVERHEAD_S / 3600.0
    gain = max(float(before) - float(after), 0.0)
    return {"tool": str(getattr(tool, "id", "")), "gain_cm2": round(gain, 1), "left_before_cm2": before,
            "left_after_cm2": after, "feed_length_m": round(L / 1000.0, 2), "passes": len(passes),
            "hours": round(hours, 3), "cm2_per_h": round(gain / hours, 2) if hours > 0 else math.inf}


def statue_finish5(tris, mesh, tool, stock, **p):
    """5-axis ball finishing on the mesh (statue.finish_passes), table by index sector or as E1."""
    return _finishing("statue_finish5", tris, tool, p)


def statue_rest(tris, mesh, tool, stock, **p):
    """Rest and pencil on the mesh with a (tapered) ball where the concave-radius map says the previous ball could
    not reach (statue.rest_faces, statue.pencil_passes)."""
    return _finishing("statue_rest", tris, tool, p)


def statue_trace(tris, mesh, tool, stock, **p):
    """V-tool tracing of valley lines (statue.feature_lines, statue.trace_passes)."""
    return _finishing("statue_trace", tris, tool, p)


GENERATORS = {"statue_rough": statue_rough, "statue_finish5": statue_finish5, "statue_rest": statue_rest,
              "statue_trace": statue_trace, REST_KIND: statue_rest_rough}

cam.GENERATORS.update(GENERATORS)


# ---------------------------------------------------------------- the table as E1 inside one step (studio.program)
def move_e1(rmoves) -> Optional[np.ndarray]:
    """Table angle (deg) per robot move from the moves' {"e1": deg} attributes, linear between moves that carry
    none (link samples added by the expansion); None when no move carries one."""
    v = np.array([float(m[3]["e1"]) if len(m) > 3 and isinstance(m[3], dict) and "e1" in m[3] else np.nan
                  for m in rmoves])
    ok = np.isfinite(v)
    if not ok.any():
        return None
    idx = np.arange(len(v))
    return np.interp(idx, idx[ok], v[ok])


def solve_e1_moves(robot, backend, work, F, rmoves, q, spins, e1_deg, yaw0: float, max_step_deg: float = 10.0):
    """Joints for moves given in the part frame with a table angle each (the table a coordinated axis). Each move is
    expressed in the frame of the table at yaw0 (turned by its own angle minus yaw0), so the arm pose is the one
    the part needs at that table angle. With a collision backend the ladder carries the table angle per rung, so the
    collision checks turn the part with it. Returns (joints, ok, spin, poses, table angles rad)."""
    from . import program
    from .planner import ladder
    e1 = np.radians(np.asarray(e1_deg, float))
    Fr = np.asarray(F, float)[:3, :3]
    out = []
    for m, e in zip(rmoves, e1):
        Rz = S.rot_z(math.degrees(e - yaw0))
        M = Fr.T @ Rz @ Fr
        a = M @ np.asarray(m[2] if len(m) > 2 else [0.0, 0.0, 1.0], float)
        out.append((m[0], M @ np.asarray(m[1], float), a) + tuple(m[3:]))
    c, s = math.cos(yaw0), math.sin(yaw0)
    Rz0 = np.eye(4)
    Rz0[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1.0]]
    wk = np.asarray(work, float) @ Rz0 @ np.asarray(F, float)
    if backend is not None and getattr(backend, "checks_collision", False):
        inv_tcp = np.linalg.inv(robot.tcp_offset)
        rungs = [[program.tool_pose(wk, m[1], m[2], sp) @ inv_tcp for sp in spins] for m in out]
        ext = [[float(e)] * len(spins) for e in e1]
        # the ladder in pieces of whole chains (a link and its pass), each seeded where the one before ended. The
        # ladder's lazy collision loop re-solves the graph after every colliding path node it removes, from the first
        # rung that lost one; over a whole roughing setup (20 k rungs, 64 nodes each) one re-solve took 15-20 s and a
        # UR10e setup with colliding nodes spread along it needed hundreds of them (6 h in Rough). A piece costs a
        # few hundred rungs per re-solve; a jump where two pieces meet falls on a link, which the link planner plans.
        by = {}
        seed, eseed = np.asarray(q, float), float(e1[0])
        bounds = _chain_starts(out) + [len(out)]
        a = 0
        while a < len(out):
            b = next((x for x in bounds if x >= a + LADDER_PIECE), len(out))
            res = ladder(rungs[a:b], backend, seed=seed, max_step=math.radians(max_step_deg), ext=ext[a:b],
                         ext_seed=eseed)
            for r, qq, ch in zip(res.rungs, res.joints, res.choice):
                by[a + r] = (qq, ch)
            if res.joints:
                seed = np.asarray(res.joints[-1], float)
                eseed = float(e1[a + res.rungs[-1]])
            a = b
        qs, oks, chosen = [], [], []
        last = np.asarray(q, float)
        for k in range(len(out)):
            if k in by:
                last = np.asarray(by[k][0])
                qs.append(last)
                oks.append(True)
                chosen.append(spins[by[k][1]])
            else:
                qs.append(last)
                oks.append(False)
                chosen.append(chosen[-1] if chosen else 0.0)
    else:
        qs, oks, chosen = _solve_bounded(robot, wk, out, q, spins)
    poses = [program.tool_pose(wk, m[1], m[2], sp) for m, sp in zip(out, chosen)]
    return qs, oks, chosen, poses, e1


CUT_KINDS = ("feed", "plunge")
LADDER_PIECE = 600        # rungs per ladder call at least (whole chains), see solve_e1_moves
_LAST_STEP: Dict[str, Optional[str]] = {"key": None}       # the REPORTS key of the step generated last


def solve_e1_cl(robot, backend, work, F, rmoves, q, spins, e1_deg, yaw0: float, max_step_deg: float = 10.0,
                clearance: float = 15.0, repair=None, posture=None, report_out: Optional[dict] = None,
                engage_refuse: str = ""):
    """solve_e1_moves, then no cut is posted that the arm cannot follow (split_unfollowed). `report_out` (a dict):
    filled with this step's own split report (reach_dropped_points and the rest), for the caller to read without
    the shared REPORTS key. Returns (moves, joints,
    ok, spin, poses, table angles deg); the moves are the input moves with the unfollowed cuts left out and a
    retract, approach and entry added around each gap. `repair` (statue_repair.settings; None = off): before a cut
    is left out, the repair ladder is tried on it (statue_repair.repair_cuts: spin, tilt about the ball centre,
    another configuration, a small table change; every candidate passes the checks of an unrepaired sample).
    `posture` (studio.posture.settings; None = the ladder's own choice): one arm posture through the step, the
    table turned before the posture changes, passes grouped by posture (studio.posture.plan); the moves may then
    come back in another order, with their links made again."""
    t0 = time.perf_counter()
    coll = backend is not None and bool(getattr(backend, "checks_collision", False))
    prep = {}
    got = None
    if posture is not None and coll:
        from . import posture as _posture
        got = _posture.plan(robot, backend, work, F, rmoves, q, spins, e1_deg, yaw0, max_step_deg, posture,
                            clearance=clearance, margin=float(posture.get("margin", 1.0)))
    if got is not None:
        rmoves, e1d_p, qs, oks, chosen, prep = got
        Fr_, wk_ = _frames(work, F, yaw0)
        poses = [_pose_of(m, e, yaw0, Fr_, wk_, c) for m, e, c in zip(rmoves, e1d_p, chosen)]
        e1 = np.radians(np.asarray(e1d_p, float))
        if repair:          # the repair ladder keeps the posture: another configuration only within it
            repair = dict(repair, config_same_posture=True,
                          config_same_wrist=str(posture.get("wrist", "free")) == "fixed")
    else:
        qs, oks, chosen, poses, e1 = solve_e1_moves(robot, backend, work, F, rmoves, q, spins, e1_deg, yaw0,
                                                    max_step_deg)
    lim = math.radians(max_step_deg)        # studio.program marks a cut sample after a larger joint step unreachable
    rmoves_in = rmoves
    rmoves, qs, oks, chosen = list(rmoves), [np.asarray(v, float) for v in qs], list(oks), list(chosen)
    e1d = np.degrees(np.asarray(e1, float)).copy()
    rrep = {}
    if repair and coll:
        from . import statue_repair
        rrep = statue_repair.repair_cuts(robot, backend, work, F, yaw0, rmoves, qs, oks, chosen, e1d, lim, repair,
                                         spins=spins)
        if rrep.get("repair_cut_fixed"):
            Fr, wk = _frames(work, F, yaw0)
            poses = [_pose_of(m, e, yaw0, Fr, wk, c) for m, e, c in zip(rmoves, e1d, chosen)]
            e1 = np.radians(e1d)
        else:
            rmoves = rmoves_in
    # the engagement rule of the stone guard (studio.stock_guard, O69): a cut sample whose cutting part meets stone
    # more than the tool's limit above the part is not posted; it is left out like a cut the arm cannot follow (the
    # pass is split around it). The tip and axis of the move decide (no spin, no table angle changes them)
    # `engage_refuse` (stock_guard.wrap): a finishing step whose engagement is not measured (no limit for the tool,
    # or no stone guard to measure it against) refuses every cut sample with that reason; never skipped
    erep = {}
    from .causes import stone_guard as _sgf
    sg_ = _sgf(backend) if coll else None
    if engage_refuse or sg_ is not None:
        ck = [k for k, m in enumerate(rmoves) if m[0] in CUT_KINDS and oks[k]]
        erep = {"engage_checked": len(ck), "engage_refused": 0,
                "engage_unset": engage_refuse or ("" if sg_.engage is not None else sg_.engage_why)}
        if ck:
            if engage_refuse:
                bad = np.ones(len(ck), bool)
            else:
                T_ = np.array([np.asarray(rmoves[k][1], float) for k in ck])
                A_ = np.array([np.asarray(rmoves[k][2] if len(rmoves[k]) > 2 else [0.0, 0.0, 1.0], float)
                               for k in ck])
                bad = sg_.engaged(T_, A_)
            for k in np.asarray(ck)[bad]:
                oks[int(k)] = False
            erep["engage_refused"] = int(bad.sum())
    from . import reuse as _reuse      # W4b: the split through the store (inputs: moves, joints, oks, backend, code)
    su_in = (list(rmoves), [np.asarray(v, float) for v in qs], list(oks), list(chosen), e1d.copy())
    moves, qs2, oks2, ch2, e2, rep = _reuse.stage(
        "split_unfollowed", lambda: _reuse.stage_key(
            "split_unfollowed", robot, [backend if coll else None], [np.asarray(work, float), np.asarray(F, float),
                                                                     float(yaw0), su_in[1], su_in[2], su_in[3],
                                                                     su_in[4], float(lim), float(clearance),
                                                                     _LAST_STEP.get("guard")], moves=su_in[0]),
        lambda: split_unfollowed(robot, backend if coll else None, work, F, yaw0, list(su_in[0]),
                                 [np.asarray(v, float) for v in su_in[1]], list(su_in[2]), list(su_in[3]),
                                 su_in[4].copy(), lim, clearance))
    rep.update(rrep)
    rep.update(erep)
    # one first cause per left-out cut sample (studio.causes); the samples are those of the moves as solved
    drop = rep.pop("reach_dropped_idx", [])
    left_at: list = []
    if coll:
        rep["left_out_causes"] = _left_out_causes(robot, backend, work, F, yaw0, spins, rmoves, e1d, drop, posture,
                                                  prep, moves, qs2, oks2, max_step_deg, left_at,
                                                  engage_all=bool(engage_refuse))
    if report_out is not None:
        report_out.update(rep)
        report_out["left_out_at"] = left_at            # for the caller only: not kept in REPORTS
        # the cable counter of the posture plan and what the stone guard took out of it (studio.posture)
        report_out.update({k_: v_ for k_, v_ in prep.items() if k_.startswith("wrist_out_of_reach")})
    rep.update(prep)
    key = _LAST_STEP.get("key")
    if key and key in REPORTS:
        REPORTS[key].update(rep, solve_s=round(time.perf_counter() - t0, 1), solve_samples=len(rmoves))
    if not rep["reach_splits"] and not rep["reach_link_marks"] and not rep["reach_subdivided"]:
        moves, qs2, oks2, ch2, poses2, e2 = list(rmoves), qs, oks, chosen, poses, np.degrees(np.asarray(e1, float))
    else:
        Fr, wk = _frames(work, F, yaw0)
        poses2 = [_pose_of(m, e, yaw0, Fr, wk, c) for m, e, c in zip(moves, e2, ch2)]
        e2 = np.asarray(e2, float)
    chk = posted_chord_check(moves, ch2)
    if chk is not None and key and key in REPORTS:
        REPORTS[key]["posted_chord"] = chk
    chk = posted_cone_check(moves)                 # a V tool: its cut samples with the link guard's rule
    if chk is not None and key and key in REPORTS:
        REPORTS[key]["posted_cone"] = chk
    return moves, qs2, oks2, ch2, poses2, e2


def _left_out_causes(robot, backend, work, F, yaw0, spins, rmoves, e_deg, drop, posture, prep, moves, qs, oks,
                     max_step_deg, at_out: Optional[list] = None, engage_all: bool = False) -> dict:
    """The cause ledger of a step's left-out cut samples `drop` (indexes into rmoves): studio.causes.first_causes in
    the arm configurations the step uses (those of its posted cuts; none posted: the main configuration of the
    posture plan; no posture plan: every branch). `engage_all`: the engagement rule refused every cut sample (no
    limit, or no stone guard to measure it): that is each sample's first cause after the roughing record."""
    from . import causes, posture as _posture
    if engage_all:
        got = np.full(len(drop), causes.CAUSES.index("stone_engagement"), int)
        if at_out is not None:
            at_out.extend([round(float(v), 6) for v in np.asarray(rmoves[int(k)][1], float)] + ["stone_engagement"]
                          for k in drop)
        return causes.ledger(got)
    br = None
    if posture is not None:
        Q = [np.asarray(q, float) for m, q, ok in zip(moves, qs, oks) if ok and m[0] in CUT_KINDS]
        codes = {int(c) for c in _posture.classify_code(robot, np.asarray(Q))} - {-1} if Q else set()
        if codes and not _posture._fixed(posture):
            codes |= {c ^ 1 for c in codes}
        br = sorted(codes) if codes else (prep.get("posture_main_branches") or None)
    tw = None
    if posture is not None and "e1_min" in posture and "e1_max" in posture:
        tw = (float(posture["e1_min"]), float(posture["e1_max"]))
    from . import reuse as _reuse      # W4b: the cause attribution through the store, keyed on its exact inputs
    got = _reuse.stage(
        "first_causes", lambda: _reuse.stage_key(
            "first_causes", robot, [backend], [np.asarray(work, float), np.asarray(F, float), float(yaw0),
                                               list(spins), np.asarray(e_deg, float), [int(k) for k in drop], br, tw,
                                               float(max_step_deg)], moves=rmoves),
        lambda: causes.first_causes(robot, backend, work, F, yaw0, spins, rmoves, e_deg, drop, branches=br,
                                    table_window=tw, max_step_deg=max_step_deg))
    if at_out is not None:
        # where each left-out cut sample is (tool tip, part frame, mm) and its cause, for the step report
        # (studio.program: the roughing record; tools/rough_close.py names the cause of the area it then skips)
        at_out.extend([round(float(v), 6) for v in np.asarray(rmoves[int(k)][1], float)] +
                      [causes.CAUSES[int(c)] if got is not None else ""] for k, c in
                      zip(drop, got if got is not None else [0] * len(drop)))
    if got is None:
        return {"total": len(drop), "causes": {}, "not_classified": len(drop)}
    return causes.ledger(got)


def _rotvec(R) -> np.ndarray:
    """Rotation vectors (n, 3) of rotation matrices (n, 3, 3): axis times angle, angle in [0, pi]."""
    R = np.asarray(R, float).reshape(-1, 3, 3)
    c = np.clip((np.trace(R, axis1=1, axis2=2) - 1.0) / 2.0, -1.0, 1.0)
    ang = np.arccos(c)
    w = np.stack([R[:, 2, 1] - R[:, 1, 2], R[:, 0, 2] - R[:, 2, 0], R[:, 1, 0] - R[:, 0, 1]], axis=1)
    s = np.sin(ang)
    out = np.zeros((len(R), 3))
    ok = s > 1e-9
    out[ok] = w[ok] / (2.0 * s[ok])[:, None] * ang[ok][:, None]
    near_pi = ~ok & (ang > 1.0)                    # angle near pi: the axis from the symmetric part
    for k in np.nonzero(near_pi)[0]:
        B = (R[k] + np.eye(3)) / 2.0
        i = int(np.argmax(np.diag(B)))
        v = B[:, i] / math.sqrt(max(B[i, i], 1e-30))
        out[k] = v / np.linalg.norm(v) * ang[k]
    return out


def _rotmat(rv) -> np.ndarray:
    """Rotation matrices (n, 3, 3) of rotation vectors (n, 3) (Rodrigues)."""
    rv = np.asarray(rv, float).reshape(-1, 3)
    ang = np.linalg.norm(rv, axis=1)
    k = np.where(ang[:, None] > 1e-12, rv / np.maximum(ang, 1e-300)[:, None], 0.0)
    K = np.zeros((len(rv), 3, 3))
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 0] = -k[:, 2], k[:, 1], k[:, 2]
    K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = -k[:, 0], -k[:, 1], k[:, 0]
    s, c = np.sin(ang)[:, None, None], np.cos(ang)[:, None, None]
    return np.eye(3)[None] + s * K + (1.0 - c) * (K @ K)


# ---------------------------------------------------------------- the guard's mesh query, compiled when present
# The cutter guard spends most of a link plan in statue.MeshQuery.closest (profile of 2026-11-21: 77 % of tier 3 on
# the Finish program, 19 ms per swept segment). The optional module _lithocam_meshquery (bindings/
# meshquery_nanobind.cpp, -DLITHOCAM_MESHQUERY=ON) answers the same query: the same candidate triangles (the cells
# MeshQuery reads), the same arithmetic per triangle, ties to the lowest face. Only the guard calls it; every other
# caller of MeshQuery keeps the numpy query. Without the module, or with LITHOCAM_GUARD_NATIVE=0 or GUARD_NATIVE
# False, the guard uses the numpy query.
MESHQUERY_MODULE = "_lithocam_meshquery"
GUARD_NATIVE = True                     # False: the numpy query (tests, A/B in one process)
GUARD_QUERY_COUNTS = {"native_calls": 0, "native_points": 0, "numpy_calls": 0, "numpy_points": 0}
_mq_cache: Dict[str, object] = {}
_mq_objects: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()     # MeshQuery -> its compiled twin


def meshquery_module():
    """The compiled _lithocam_meshquery module, or None. Looks for an importable module, then a file named
    _lithocam_meshquery*.pyd / .so in LITHOCAM_MESHQUERY_CORE, LITHOCAM_CORE, the repo's build_py/Release and
    build_py. sys.path is not changed. LITHOCAM_GUARD_NATIVE=0 answers None."""
    if os.environ.get("LITHOCAM_GUARD_NATIVE", "").strip().lower() in ("0", "false", "no", "off"):
        return None
    if "mod" in _mq_cache:
        return _mq_cache["mod"]
    mod = None
    try:
        from lithocam import _lithocam_meshquery as mod  # type: ignore  (the module a wheel bundles)
    except ImportError:
        mod = None
    try:
        if mod is None:
            import _lithocam_meshquery as mod  # type: ignore
    except ImportError:
        repo = Path(__file__).resolve().parents[4]
        for d in [os.environ.get("LITHOCAM_MESHQUERY_CORE", ""), os.environ.get("LITHOCAM_CORE", ""),
                  repo / "build_py" / "Release", repo / "build_py"]:
            if not d or not Path(d).is_dir():
                continue
            hits = sorted(q for q in Path(d).iterdir() if q.name.startswith(MESHQUERY_MODULE + ".") and
                          q.suffix in (".pyd", ".so"))
            for q in hits:
                try:
                    spec = importlib.util.spec_from_file_location(MESHQUERY_MODULE, str(q))
                    m = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(m)
                    mod = m
                    break
                except (ImportError, OSError):
                    continue
            if mod is not None:
                break
    _mq_cache["mod"] = mod
    return mod


def _guard_threads() -> int:
    """Threads of one compiled guard query: LITHOCAM_GUARD_THREADS, else LITHOCAM_THREADS (a worker's share), else
    up to 4. The answer does not depend on it."""
    for k in ("LITHOCAM_GUARD_THREADS", "LITHOCAM_THREADS"):
        v = os.environ.get(k, "").strip()
        if v.isdigit() and int(v) > 0:
            return int(v)
    return max(1, min(4, os.cpu_count() or 1))


def _native_query(query):
    """The compiled twin of a statue.MeshQuery (built once per query object), or None."""
    if not GUARD_NATIVE:
        return None
    mod = meshquery_module()
    if mod is None:
        return None
    nq = _mq_objects.get(query)
    if nq is None:
        nq = mod.GridQuery(np.ascontiguousarray(query.V, dtype=np.float64),
                           np.ascontiguousarray(query.F, dtype=np.int64), float(query.h))
        _mq_objects[query] = nq
    return nq


_mq_outward: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()


def _outward(query) -> float:
    """+1 when the mesh's faces wind with their normals outward (positive signed volume), -1 when inward: the
    sign of the vertex normals as "outside". Once per query object."""
    v = _mq_outward.get(query)
    if v is None:
        T = query.V[query.F]
        v = 1.0 if float(np.einsum("ij,ij->i", T[:, 0], np.cross(T[:, 1], T[:, 2])).sum()) >= 0 else -1.0
        _mq_outward[query] = v
    return v


def guard_closest(query, P, rmax: float):
    """statue.MeshQuery.closest(P, rmax) for the cutter guard: the compiled query when present, else numpy."""
    nq = _native_query(query)
    if nq is None:
        GUARD_QUERY_COUNTS["numpy_calls"] += 1
        GUARD_QUERY_COUNTS["numpy_points"] += len(P)
        return query.closest(P, rmax)
    P = np.ascontiguousarray(np.atleast_2d(np.asarray(P, float)), dtype=np.float64)
    GUARD_QUERY_COUNTS["native_calls"] += 1
    GUARD_QUERY_COUNTS["native_points"] += len(P)
    return nq.closest(P, max(int(math.ceil(float(rmax) / query.h)), 1), _guard_threads() if len(P) >= 4096 else 1)


def guard_signed(query, P, rmax: float):
    """statue.MeshQuery.signed(P, rmax) on guard_closest (the same sign rule: the vertex normals interpolated at
    the closest point)."""
    if _native_query(query) is None:
        return query.signed(P, rmax)
    P = np.atleast_2d(np.asarray(P, float))
    d, Q, fid, W = guard_closest(query, P, rmax)
    ok = fid >= 0
    s_ = np.ones(len(d))
    if ok.any():
        nrm = np.einsum("ij,ijk->ik", W[ok], query.VN[query.F[fid[ok]]])
        s_[ok] = np.where(np.einsum("ij,ij->i", P[ok] - Q[ok], nrm) < 0, -1.0, 1.0)
    return s_ * d, Q


_mq_pseudo: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()     # MeshQuery -> its pseudo-normals


def guard_side(query, P, d, fid, W) -> np.ndarray:
    """The signed distance of points P from their closest points (d, fid, W of guard_closest): negative inside.
    The sign is the angle-weighted pseudo-normal's of the closest face, edge or vertex (Baerentzen and Aanaes 2005;
    meshsimplify._PseudoNormals), which is exact for a closed, consistently oriented mesh. MeshQuery.signed's
    sign (area-weighted vertex normals interpolated over the face) is not: measured 2026-11-22 on the statue, 219
    chain centres of 16 tapered-ball cut poses 1 to 3 mm outside the stone beside sharp folds read as inside, none
    of them inside by ray parity."""
    pn = _mq_pseudo.get(query)
    if pn is None:
        from .. import meshsimplify
        pn = meshsimplify._PseudoNormals(np.asarray(query.V, float), np.asarray(query.F, np.int64))
        _mq_pseudo[query] = pn
    return pn.signed(np.asarray(P, float), np.asarray(d, float), np.asarray(fid, np.int64), np.asarray(W, float)) \
        * _outward(query)


class CutterGuard:
    """A planner backend for the links of a statue step: the inner backend's checks plus the cutter itself against
    the part. The Tesseract cell holds the spindle stack only (planner.CellBackend: the cutter touches the stone, so
    it is not collision geometry), so a replanned link could move the ball, the shank and the extension holder
    through the stone (second fast loop, 2026-11-16: posted link moves with the ball up to 7.5 mm in the part).
    Here a configuration collides when the ball (exact distance, MeshQuery) enters the part by more than ball_tol or
    the body above the ball (flutes, shank, extension; the step's part field) comes nearer than its radius. Swept
    checks sample the joint motion at <= 1 mm of TCP travel and <= 1 deg of axis turn (extra_swept; linkplan calls
    it after the arm-only fast check). Everything else is the inner backend's (ik, place_part, cell, table_axis)."""

    # Which check rules (2026-11-16, statue_fast3): one body, one mechanism.
    # - The cutting part (ball and flutes) against the part: this guard, exact (MeshQuery), always. The cell allows
    #   the cutting part to touch the part (planner.CellBackend.set_cutter), so it is checked only here.
    # - The rigid bodies (shank above the flutes, extension holder, collet nut, spindle): the cell, when it holds
    #   the cutter's rigid bodies (backend.holds_cutter_body(); body=False here). Only when it does not (no
    #   set_cutter, a tool without flute length or shank data) does this guard check them, on the step's voxel
    #   field (body=True, the 2cd21f3 behaviour), and the step says so in its messages.
    CUTTING_STEP_MM = 2.0     # spacing of the spheres along the flutes: the capsule is under-read by <= h^2 / (8 r)
    SWEPT_MM = 1.0            # motion checks: largest tip travel (part frame) between two checked poses
    SWEPT_DEG = 1.0           # ... and largest turn of the tool axis
    SWEPT_MAX = 20000         # samples of one motion at most; a motion that needs more is answered "contact"

    def __init__(self, inner, robot, work, F, yaw0: float, model, cutter, ball_tol: float = 0.3, body: bool = True):
        self.inner, self.robot = inner, robot
        self.model, self.cutter, self.ball_tol = model, cutter, float(ball_tol)
        self.body = bool(body)
        self.work, self.F, self.yaw0 = np.asarray(work, float), np.asarray(F, float), float(yaw0)
        self.Fr = self.F[:3, :3]
        self.t_from = cutter.centre_offset() + max(cutter.r, 1.5 * model.field.cell)
        self.checks = 0
        self.hit_count = 0
        self._placed_yaw = None   # the table angle place_part last set (a part that is a fixed obstacle)

    def __getattr__(self, name):
        if name.startswith("in_collision"):       # a batch check the guard lacks would skip its own checks (O96)
            raise AttributeError(name)
        return getattr(self.inner, name)
    @property
    def checks_collision(self):
        return True

    def place_part(self, work, yaw: float):
        """The inner backend's place_part, and the angle is remembered: a check without an angle (in_collision(q))
        turns the part where the cell has it, not to the step's angle (2026-11-17: linkplan places a fixed-table
        part per sample and asks in_collision(q))."""
        f = getattr(self.inner, "place_part", None)
        if f is not None:
            f(work, yaw)                     # positioner fix 12: remembered only once the inner backend placed it
        self._placed_yaw = float(yaw)

    def _angle_now(self) -> float:
        """The table angle the cell holds now: the table joint's or the last place_part's, else the step's. Positioner
        fix 11: the inner cell's axes decide (planner.ext_axes), never a cached flag; on a two-axis positioner the
        guard's angle is the held E2 (e12[1], see _axis_rows)."""
        from .planner import ext_axes
        ne = ext_axes(self.inner)[0]
        if ne == 1 and getattr(self.inner, "e1", None) is not None:
            return float(self.inner.e1)
        if ne == 2 and getattr(self.inner, "e12", None) is not None:
            return float(self.inner.e12[1])
        # positioner fix 12: read from the guard itself (a guard made without __init__ never borrows the inner's)
        placed, yaw0 = vars(self).get("_placed_yaw"), vars(self).get("yaw0")
        if placed is not None:
            return placed
        if yaw0 is None:
            raise ValueError("the guard holds no step angle (yaw0): it was made without __init__")
        return yaw0

    tilt = None    # E1 (rad) the guard's frames hold on a two-axis positioner; None = the pair the inner backend holds

    def _held_pair(self):
        """(the (E1, E2) pair the inner backend holds, None) or (None, reason) (positioner.real_check)."""
        from .. import positioner as pz
        e12 = getattr(self.inner, "e12", None)
        if e12 is None:
            return None, "the inner backend holds no (E1, E2) pair (e12)"
        return pz.real_check(e12, "the held E1/E2 pair (e12)", (2,))

    def _tilt_ref(self):
        """(the E1 the guard's frames hold, None) or (None, reason). Positioner fix 12: `tilt` checked with
        positioner.real_check (NaN, inf, a bool refused, never cast); None = the inner's held E1."""
        from .. import positioner as pz
        if self.tilt is not None:
            t, why = pz.real_check(self.tilt, "the guard's tilt", ())
            return (None, why) if why else (float(t), None)
        a, why = self._held_pair()
        return (None, why) if why else (float(a[0]), None)

    def _held_angle(self):
        """(the guard's angle when no axis value is given, None) or (None, reason). Positioner fix 12: on a two-axis
        positioner the held E2, and the held E1 must be the tilt the guard's frames hold (else refused); otherwise
        _angle_now(). Positioner fix 13: refused flags of the inner (ext_axes) refuse; on one axis the held e1 is
        checked with positioner.real_check (a bool, NaN or inf refused, never cast)."""
        from .. import positioner as pz
        from .planner import ext_axes
        ne, why = ext_axes(self.inner)
        if why:
            return None, why
        if ne == 1 and getattr(self.inner, "e1", None) is not None:
            a, why = pz.real_check(self.inner.e1, "the held table angle (e1)", ())
            return (None, why) if why else (float(a), None)
        ev = getattr(getattr(self.inner, "cell", None), "ext_values", None) if ne == 1 else None
        if ev is not None:      # positioner fix 14: a backend with no e1 (TesseractBackend): its cell's held value
            a, why = pz.real_check(ev, "the held table angle (cell ext_values)")
            if why or a.size != 1:
                return None, why or "the cell holds {} values on a one-axis table, not one angle".format(a.size)
        if ne != 2:
            return self._angle_now(), None
        a, why = self._held_pair()
        if why:
            return None, why
        ref, why = self._tilt_ref()
        if why:
            return None, why
        if float(a[0]) != ref:
            return None, "the held E1 {!r} is not the tilt {!r} the guard's frames hold: refused".format(float(a[0]), ref)
        return float(a[1]), None

    def _axis_rows(self, E, n: int):
        """(the axis values per row as given, the guard's own angle per row (n,), None) or (None, None, reason).
        Positioner fix 11: on an inner cell with one table axis or none, one angle or n angles (as before, but checked
        with positioner.real_check, never cast). On a two-axis positioner (planner.ext_axes of the inner) one (E1, E2)
        pair or (n, 2) pairs: the guard models the part turning about the work frame's z, which is E2 while E1 stays at
        the tilt the guard's frames hold (`tilt`, else the inner's held e12[0]); a pair with another E1 is refused,
        the guard cannot follow a tilting part."""
        from .. import positioner as pz
        from .planner import ext_axes
        a, why = pz.real_check(E, "the axis values")
        if why:
            return None, None, why
        ne, why = ext_axes(self.inner)                  # positioner fix 13: refused flags refuse, never one axis
        if why:
            return None, None, why
        if ne == 2:
            # positioner fix 12: on a two-axis positioner only (E1, E2) pairs (a single angle is not its pose), and E1
            # must equal the tilt exactly (no tolerance: symmetric, no rounding edge; the guard's frames hold that E1)
            if a.ndim not in (1, 2) or a.shape[-1] != 2:
                return None, None, "the axis values have shape {}: a two-axis positioner takes (E1, E2) pairs".format(
                    a.shape)
            rows = np.tile(a, (n, 1)) if a.shape == (2,) else a
            if rows.shape != (n, 2):
                return None, None, "the (E1, E2) rows have shape {}, not ({}, 2)".format(a.shape, n)
            ref, why = self._tilt_ref()
            if why:
                return None, None, "an (E1, E2) pair, but no E1 the guard's frames hold: " + why
            if np.any(rows[:, 0] != ref):
                return None, None, "E1 {} is not the tilt {!r} the guard's frames hold: the guard cannot follow a " \
                                   "tilting part, refused".format(rows[:, 0].tolist(), ref)
            return rows, rows[:, 1].copy(), None
        try:
            rows = np.broadcast_to(a, (n,))
        except ValueError:
            return None, None, "the axis values have shape {}, not one angle or {} angles".format(a.shape, n)
        return rows, np.array(rows, float), None

    def _guard_angle(self, e):
        """(the guard's own angle of one axis value (an angle, or an (E1, E2) pair: _axis_rows), None) or (None,
        reason)."""
        rows, ang, why = self._axis_rows(e, 1)
        return (None, why) if why else (float(ang[0]), None)

    def _refuse(self, why: str, n: Optional[int] = None):
        from .planner import _axes_refused
        return _axes_refused(self.inner, why, n)

    def _base(self):
        c, s = math.cos(self.yaw0), math.sin(self.yaw0)
        Rz0 = np.eye(4)
        Rz0[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1.0]]
        return self.work @ Rz0 @ self.F

    def _part_poses(self, Q, E):
        """Tip (mm) and tool axis per configuration, in the part frame, at table angles E (rad)."""
        T = self.robot.tcp_many(np.asarray(Q, float).reshape(-1, self.robot.dof))
        return self._part_poses_T(T, E)

    def _part_poses_T(self, T, E):
        """Tip (mm) and tool axis per TCP pose T (n, 4, 4) in the robot base frame, in the part frame at table angles
        E (rad)."""
        base = self._base()
        tips, axes = np.empty((len(T), 3)), np.empty((len(T), 3))
        for k, (Tk, e) in enumerate(zip(T, E)):
            M = np.eye(4)
            M[:3, :3] = self.Fr.T @ S.rot_z(math.degrees(float(e) - self.yaw0)) @ self.Fr
            P = np.linalg.inv(base @ M) @ Tk
            tips[k], axes[k] = P[:3, 3] * 1000.0, -P[:3, 2]
        return tips, axes

    def hits(self, Q, E) -> np.ndarray:
        """True per configuration where the cutter meets the part."""
        Q = np.asarray(Q, float).reshape(-1, self.robot.dof)
        E = np.broadcast_to(np.asarray(self.yaw0 if E is None else E, float), (len(Q),))
        tips, axes = self._part_poses(Q, E)
        return self._hits_at(tips, axes)

    def _hits_at(self, tips, axes) -> np.ndarray:
        off, r = self.cutter.centre_offset(), self.cutter.r
        if self.body:
            bad = ~S.body_clear(self.model.field, tips, axes, self.cutter, self.t_from, 0.0)
            if off > 0:
                d, *_ = guard_closest(self.model.query, tips + off * axes, r + 1.0)
                bad |= np.isfinite(d) & (d < r - self.ball_tol)
        else:
            bad = self.cutting_refused(tips, axes)
        self.checks += len(tips)
        self.hit_count += int(bad.sum())
        return bad

    # ------------------------------------------------------------------------------------------- motion checks
    def _part_poses_many(self, T, E):
        """_part_poses_T for many poses at once (the same frames; used by the motion sampling)."""
        T = np.asarray(T, float).reshape(-1, 4, 4)
        E = np.asarray(E, float).reshape(len(T))
        Binv = np.linalg.inv(self._base())
        c, s = np.cos(E - self.yaw0), np.sin(E - self.yaw0)
        Rz = np.zeros((len(E), 3, 3))
        Rz[:, 0, 0], Rz[:, 0, 1], Rz[:, 1, 0], Rz[:, 1, 1], Rz[:, 2, 2] = c, -s, s, c, 1.0
        Mr = np.einsum("ji,njk,kl->nil", self.Fr, Rz, self.Fr)            # Fr^T Rz Fr per pose
        P = np.einsum("ij,njk->nik", Binv, T)
        R = np.einsum("nji,njk->nik", Mr, P[:, :3, :3])                    # M^-1 = M^T (a rotation)
        p = np.einsum("nji,nj->ni", Mr, P[:, :3, 3])
        return p * 1000.0, -R[:, :, 2]

    def _moves_hit(self, poses_at, m: int, hits_fn=None) -> np.ndarray:
        """True per motion j < m where the cutter meets the part anywhere on it. poses_at(j, t) -> (tips mm, axes) in
        the part frame for motion indices j and parameters t in [0, 1]. Each motion is sampled until no two
        neighbouring samples are more than SWEPT_MM apart (tip) or SWEPT_DEG (axis); a motion that would need more
        than SWEPT_MAX samples is answered as a contact (never assumed free)."""
        hits_fn = self._hits_at if hits_fn is None else hits_fn
        out = np.zeros(m, bool)
        if m == 0:
            return out
        j = np.arange(m)
        ta, aa = poses_at(j, np.zeros(m))
        tb, ab = poses_at(j, np.ones(m))
        chord = np.linalg.norm(tb - ta, axis=1)
        turn = np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", aa, ab), -1.0, 1.0)))
        n = np.maximum(1, np.ceil(np.maximum(chord / self.SWEPT_MM, turn / self.SWEPT_DEG))).astype(np.int64)
        live = np.ones(m, bool)
        for _ in range(8):
            idx = np.nonzero(live)[0]
            if not len(idx):
                break
            too = n[idx] > self.SWEPT_MAX
            out[idx[too]] = True                           # too long to sample: a contact, never assumed free
            live[idx[too]] = False
            idx = idx[~too]
            if not len(idx):
                break
            cnt = n[idx] + 1
            pos = np.repeat(np.arange(len(idx)), cnt)
            jj = idx[pos]
            off = np.repeat(np.cumsum(cnt) - cnt, cnt)
            t = (np.arange(int(cnt.sum())) - off) / np.repeat(n[idx], cnt)
            tips, axes = poses_at(jj, t)
            gap = np.linalg.norm(np.diff(tips, axis=0), axis=1)
            ang = np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", axes[:-1], axes[1:]), -1.0, 1.0)))
            same = jj[1:] == jj[:-1]
            need = np.zeros(m)
            np.maximum.at(need, jj[1:][same], np.maximum(gap[same] / self.SWEPT_MM, ang[same] / self.SWEPT_DEG))
            fine = need[idx] <= 1.0 + 1e-9
            if fine.any():
                # sampled finely enough: check and retire the converged motions at once
                keep = fine[pos]
                tk, ak, jk = tips[keep], axes[keep], jj[keep]
                hit = np.zeros(len(jk), bool)
                for a in range(0, len(jk), 50000):
                    hit[a:a + 50000] = hits_fn(tk[a:a + 50000], ak[a:a + 50000])
                np.logical_or.at(out, jk, hit)
                live[idx[fine]] = False
            if fine.all():
                break
            grow = idx[~fine]
            n[grow] = np.maximum(n[grow] + 1, np.ceil(n[grow] * need[grow] * 1.05)).astype(np.int64)
        if live.any():
            out[live] = True                               # not converged: a contact, never assumed free
        return out

    def joint_moves_hit(self, QA, QB, EA, EB) -> np.ndarray:
        """True per joint-interpolated motion QA[j] -> QB[j] (table EA[j] -> EB[j] rad, linear) where the cutter meets
        the part (cutting part exact; the rigid bodies on the field when body=True)."""
        QA = np.asarray(QA, float).reshape(-1, self.robot.dof)
        QB = np.asarray(QB, float).reshape(-1, self.robot.dof)
        EA, EB = np.asarray(EA, float).reshape(len(QA)), np.asarray(EB, float).reshape(len(QA))

        def at(j, t):
            Q = QA[j] + (QB[j] - QA[j]) * t[:, None]
            return self._part_poses_many(self.robot.tcp_many(Q), EA[j] + (EB[j] - EA[j]) * t)
        return self._moves_hit(at, len(QA))

    def pose_moves_hit(self, TA, TB, EA, EB) -> np.ndarray:
        """True per straight TCP motion TA[j] -> TB[j] (robot base frame, m; position linear, orientation slerp: a
        posted linear move) with the table EA[j] -> EB[j] (rad, linear) where the cutter meets the part."""
        TA = np.asarray(TA, float).reshape(-1, 4, 4)
        TB = np.asarray(TB, float).reshape(-1, 4, 4)
        EA, EB = np.asarray(EA, float).reshape(len(TA)), np.asarray(EB, float).reshape(len(TA))
        rel = np.einsum("nji,njk->nik", TA[:, :3, :3], TB[:, :3, :3])        # Ra^T Rb
        rv = _rotvec(rel)

        def at(j, t):
            R = np.einsum("nij,njk->nik", TA[j, :3, :3], _rotmat(rv[j] * t[:, None]))
            T = np.zeros((len(j), 4, 4))
            T[:, :3, :3] = R
            T[:, :3, 3] = TA[j, :3, 3] + (TB[j, :3, 3] - TA[j, :3, 3]) * t[:, None]
            T[:, 3, 3] = 1.0
            return self._part_poses_many(T, EA[j] + (EB[j] - EA[j]) * t)
        return self._moves_hit(at, len(TA))

    # Conservative refusal (2026-11-21, TOLERANCE_BUDGET 5.2). Today's chain (cutting_pen) reads an obstacle point
    # between two spheres short: at spacing h and radius r it can pass an exact penetration of
    # r - sqrt((r - tol)^2 - h^2 / 4) (0.37 mm for r 8, 0.49 mm for r 3 at tol 0.3) and cannot bound the tapered
    # ball. The guard refuses where an upper bound of the exact penetration (pen_bound) exceeds ball_tol: first on a
    # CUTTING_STEP_MM chain; a pose that bound refuses and today's reading passes is measured again on a FINE_STEP_MM
    # chain (exact near the threshold) and refused only if that bound exceeds ball_tol too. Every pose today's
    # reading refuses stays refused.
    FINE_STEP_MM = 0.25

    # Inside rule (2026-11-21, planner4 item 3, approved by the owner). Until now a chain centre the mesh confirms
    # inside the stone refused the pose whatever its depth, so a V tip 0.05 mm under the surface was refused although
    # its true penetration (tip radius plus depth) is under ball_tol. "depth": such a centre gets its exact depth, and
    # the penetration there is the depth plus the radius, against the same ball_tol. A pose with an inside centre
    # whose radius plus depth exceeds ball_tol is refused at once. Otherwise the pose is measured on a chain with
    # INSIDE_STEP_MM spacing up to INSIDE_ABOVE_MM above its highest inside centre: the depth of a point of the axis
    # is 1-Lipschitz, so between two centres (a from the lower, h apart) it is at most min(depth_k + a, depth_k+1 +
    # h - a), and a point of the body at radius rho is at most rho deeper than its axis point. That bound exceeds
    # radius plus depth by at most h / 2 + h tan(half angle). A centre with no surface within two field cells stays
    # refused. Poses without an inside centre are computed as before; no tolerance changes.
    # The sign is the exact one (guard_side: angle-weighted pseudo-normals), not MeshQuery.signed's.
    # Inside is decided by the mesh for every centre whose closest point is known (the sign of the first query, at
    # no extra query), not only for centres in an occupied voxel: a voxel is occupied by its centre, so with a 4 mm
    # field a point up to about a cell under the surface can sit in a free voxel, and the strict rule read such a
    # centre as outside, at its distance. Under "depth" it is inside at that depth, so some poses the strict rule
    # passed are refused (a real penetration it missed). "strict" is the rule until today, kept for the before and
    # after count.
    INSIDE_RULE = "depth"
    INSIDE_STEP_MM = 0.02
    INSIDE_ABOVE_MM = 0.5

    def _chain(self, h_max: float):
        """Today's sphere chain: centres t (mm from the tip along the axis) at spacing <= h_max from the ball centre
        (another kind: from its radius) to the flute top, and the radii rad (the ball radius at the ball centre, the
        cutting radius at each centre above it)."""
        c = self.cutter
        t0 = c.centre_offset() if c.centre_offset() > 0 else c.radius
        top = max(float(c.flute), t0)
        n = int(math.ceil((top - t0) / float(h_max) - 1e-9))
        t = np.linspace(t0, top, n + 1) if n > 0 else np.array([t0])
        rad = np.array([c.r if k == 0 and c.centre_offset() > 0 else max(c.radius_at(x), c.r) for k, x in
                        enumerate(t)])
        return t, rad

    def profile(self, x) -> np.ndarray:
        """The cutting radius (mm) of the tool's geometry at heights x (mm from the tip) above the ball centre (ball
        and tapered ball) or the tip (other kinds), to the flute length: the flute radius of a ball, flat or bull
        cutter; a tapered ball's flank tangent to its ball (r / cos a at the ball centre, widening by tan a per mm
        up to the radius); a V tool's flank from its tip radius. The Cutter's stack is this profile in 2 mm steps
        taken at each step's top (the tapered ball's within r (1 / cos a - 1) of it)."""
        c = self.cutter
        x = np.asarray(x, float)
        if c.kind in ("taper", "cone"):
            ta = math.tan(c.half_angle)
            base, start = (c.r / math.cos(c.half_angle), c.r) if c.kind == "taper" else (c.r, 0.0)
            return np.minimum(base + np.maximum(x - start, 0.0) * ta, max(c.radius, base))
        return np.full(x.shape, float(c.radius))

    def _bound_chain(self, h_max: float):
        """The chain of the bound: centres t at spacing <= h_max from the ball centre (another kind: from the tip) to
        the flute top, and per segment between two centres the largest cutting radius of the tool's geometry on it
        (rseg, profile). Below the ball centre the ball is a sphere (_bound)."""
        c = self.cutter
        t0 = c.centre_offset() if c.centre_offset() > 0 else 0.0
        top = max(float(c.flute), t0 + 1e-6)
        n = max(int(math.ceil((top - t0) / float(h_max) - 1e-9)), 1)
        t = np.linspace(t0, top, n + 1)
        return t, np.maximum(self.profile(t[:-1]), self.profile(t[1:]))       # the profile never decreases

    def _distances(self, tips, axes, t, rq):
        """Mesh distance (mm) of every sphere centre (n, m) whose distance may be below rq (per centre); inf for the
        others. Prefilter on the step's voxel field (part and table; error under 1.5 cells by Field's own bound): a
        centre the field puts farther than rq plus two cells is not queried; centres outside the field's grid are
        always queried exactly. Also sets _inside (centres in an occupied voxel)."""
        P = tips[:, None, :] + axes[:, None, :] * t[None, :, None]          # (n, m, 3) sphere centres
        RQ = np.broadcast_to(np.asarray(rq, float)[None, :], P.shape[:2])
        fld = self.model.field
        q = np.rint((P - fld.origin) / fld.cell).astype(np.int64)
        in_grid = np.all((q >= 0) & (q < np.array(fld.shape)), axis=-1)
        fd = fld.dist(P)
        need = ~in_grid | (fd < RQ + 2.0 * fld.cell)
        D = np.full(P.shape[:2], np.inf)
        self._found = None
        if need.any():
            rmax = float(np.max(rq)) + 1.0
            d, Qc, fid, W = guard_closest(self.model.query, P[need], rmax)
            D[need] = d
            self._found = (need, Qc, fid, W, rmax)     # the closest points: _deep reads the sign from them
        self._inside = in_grid & (fd < 0)
        self._P = P
        return D

    def cutting_pen(self, tips, axes) -> np.ndarray:
        """How far (mm) the cutting part (ball and flutes, as spheres of the cutting radius every CUTTING_STEP_MM
        along the axis from the ball centre to the flute top) enters the part, per pose; <= 0 = clear. Exact mesh
        distance (MeshQuery); poses whose ball centre is farther than the flute length plus the radius are clear.
        This is today's chain reading: it can read short between spheres (pen_bound gives an upper bound)."""
        tips, axes = np.atleast_2d(tips), np.atleast_2d(axes)
        if not len(tips):
            return np.full(0, -np.inf)
        t, rad = self._chain(self.CUTTING_STEP_MM)
        D = self._distances(tips, axes, t, rad)
        return np.where(np.isfinite(D), rad[None, :] - D, -np.inf).max(axis=1)

    def _bound(self, D, t, rseg, DEP=None):
        """Upper bound of the exact penetration per pose from lower bounds D (n, m) of the centres' distances to the
        part. An obstacle point at height u in the segment [t_k, t_k+1] (length h) and distance rho from the axis
        is at least D_k from centre k and D_k+1 from centre k+1, so rho^2 >= max(D_k^2 - a^2, D_k+1^2 - (h - a)^2)
        with a = u - t_k; the smallest such rho over a is rho_min, and the point's radial depth under the segment's
        radius is at most rseg - rho_min. Below the ball centre the ball is a sphere: depth <= r - D_0.
        DEP (n, m), the inside rule "depth": the depth (mm, > 0) of each centre inside the stone, 0 for the others.
        The signed depth of a centre is DEP inside and at most -D outside; it is 1-Lipschitz along the axis, so on a
        segment it is at most v = max over a of min(s_k + a, s_k+1 + h - a), and a body point there is at most rseg
        deeper: rseg + v. A segment with an inside centre takes that bound (the first one assumes both centres
        outside); the others take the smaller of the two. Below an inside ball centre: r + DEP_0."""
        h = np.diff(t)[None, :]
        A2, B2 = D[:, :-1] ** 2, D[:, 1:] ** 2
        a = np.clip((A2 - B2 + h * h) / (2.0 * h), 0.0, h)
        rho2 = np.maximum(A2 - a * a, B2 - (h - a) ** 2)
        seg = rseg[None, :] - np.sqrt(np.maximum(rho2, 0.0))
        if DEP is None:
            out = seg.max(axis=1)
            if self.cutter.centre_offset() > 0:
                out = np.maximum(out, self.cutter.r - D[:, 0])
            return out
        sd = np.where(DEP > 0, DEP, -D)                                   # signed depth, an upper bound
        sa, sb = sd[:, :-1], sd[:, 1:]
        x = np.clip((sb - sa + h) / 2.0, 0.0, h)
        lip = rseg[None, :] + np.minimum(sa + x, sb + (h - x))
        ins = (DEP[:, :-1] > 0) | (DEP[:, 1:] > 0)
        out = np.where(ins, lip, np.minimum(seg, lip)).max(axis=1)
        if self.cutter.centre_offset() > 0:
            out = np.maximum(out, self.cutter.r + sd[:, 0])
        return out

    def _pen_bound(self, tips, axes, h_max: float, tol: Optional[float]):
        """pen_bound; with tol the distances are queried only as far as a bound over tol needs."""
        t, rseg = self._bound_chain(h_max)
        rn, hn, rq = self._bound_radii(t, rseg, tol)
        D = self._distances(tips, axes, t, rq)
        deep, DEP = self._deep(D, rn)
        D = np.where(np.isfinite(D), D, rq[None, :])                       # not queried: at least rq away
        out = np.where(deep, np.inf, self._bound(D, t, rseg))
        return self._inside_poses(out, deep, DEP, t, rn, tips, axes, tol)

    def _inside_poses(self, out, deep, DEP, t, rn, tips, axes, tol):
        """The bound `out` with the poses that have an inside centre (DEP of _deep, the inside rule "depth") set:
        inf when a centre's radius plus depth exceeds ball_tol, else the bound of the pose on the inside chain."""
        if DEP is None:
            return out
        has = (DEP > 0).any(axis=1) & ~deep
        if not has.any():
            return out
        rc = self.profile(t)                              # the tool's radius at each centre (the ball's at its centre)
        over = has & ((np.where(DEP > 0, rc[None, :] + DEP, -np.inf)).max(axis=1) > self.ball_tol)
        out = np.where(over, np.inf, out)
        rest = np.nonzero(has & ~over)[0]
        if len(rest):
            top = float(t[np.nonzero((DEP[rest] > 0).any(axis=0))[0].max()])
            out[rest] = self._inside_bound(tips[rest], axes[rest], top, tol)
        return out

    def _inside_bound(self, tips, axes, t_in: float, tol: Optional[float]):
        """The bound of poses with a centre inside the stone no higher than t_in (mm from the tip): a chain at
        INSIDE_STEP_MM from the chain start to INSIDE_ABOVE_MM above t_in, FINE_STEP_MM above that; every centre in
        an occupied voxel is asked for its sign."""
        c = self.cutter
        t0 = c.centre_offset() if c.centre_offset() > 0 else 0.0
        top = max(float(c.flute), t0 + 1e-6)
        t1 = min(top, t_in + self.INSIDE_ABOVE_MM)
        n1 = max(int(math.ceil((t1 - t0) / self.INSIDE_STEP_MM - 1e-9)), 1)
        lo = np.linspace(t0, t1, n1 + 1)
        n2 = int(math.ceil((top - t1) / self.FINE_STEP_MM - 1e-9)) if top > t1 + 1e-9 else 0
        t = np.r_[lo, np.linspace(t1, top, n2 + 1)[1:]] if n2 > 0 else lo
        rseg = np.maximum(self.profile(t[:-1]), self.profile(t[1:]))
        rn, hn, rq = self._bound_radii(t, rseg, tol)
        D = self._distances(tips, axes, t, rq)
        deep, DEP = self._deep(D, rn, every=True)
        D = np.where(np.isfinite(D), D, rq[None, :])
        if DEP is None:
            DEP = np.zeros(D.shape)
        return np.where(deep, np.inf, self._bound(D, t, rseg, DEP))

    def _bound_radii(self, t, rseg, tol: Optional[float]):
        """Per centre of a bound chain: the largest radius and segment beside it, and the query radius (with tol,
        only as far as a bound over tol needs)."""
        h = np.diff(t)
        rn, hn = np.zeros(len(t)), np.zeros(len(t))
        rn[:-1], hn[:-1] = rseg, h
        rn[1:], hn[1:] = np.maximum(rn[1:], rseg), np.maximum(hn[1:], h)
        if self.cutter.centre_offset() > 0:
            rn[0] = max(rn[0], self.cutter.r)
        lim = rn if tol is None else np.maximum(rn - tol, 0.0)
        return rn, hn, np.sqrt(lim ** 2 + hn ** 2)

    def _deep(self, D, rad, every: bool = False):
        """(deep, DEP). deep: True per pose that is refused for a sphere centre inside the stone. A surface distance
        alone reads such a centre as clear (farther than its radius) or as a shallow contact. Inside = an occupied
        voxel of the field that the mesh confirms: the centre's signed distance (vertex normals) is negative, or no
        surface lies within two cells. A voxel alone is not enough: it holds points up to a cell outside the surface
        (2026-11-21: a 4 mm field put TB2L centres 1 to 2.6 mm outside the stone in occupied voxels).
        INSIDE_RULE "strict" (the rule until 2026-11-21): centres in an occupied voxel whose reading does not
        already exceed ball_tol are asked; every confirmed one makes its pose deep; DEP is None. "depth": only a
        centre with no surface within two cells does; DEP (n, m) holds the depth (mm) of every centre with a
        negative signed distance and 0 for the others (None when there is none)."""
        hit = np.zeros(D.shape, bool)
        if self.INSIDE_RULE == "strict":
            cand = self._inside & (D > np.asarray(rad)[None, :] - self.ball_tol)
            if not cand.any():
                return np.zeros(len(D), bool), None
            sd, _ = guard_signed(self.model.query, self._P[cand], 2.0 * self.model.field.cell)
            hit[cand] = (sd < 0) | ~np.isfinite(sd)
            return hit.any(axis=1), None
        # "depth": the sign of every centre whose closest point is known (the query of _distances: no second
        # query), so a centre inside the stone is found whatever its voxel says (a voxel is occupied by its centre,
        # so a point up to a cell inside the surface can lie in a free voxel, and read as clear by its distance)
        DEP = None
        rmax = 0.0
        if self._found is not None:
            # only a distance within the searched radius is the distance to the surface (farther candidates are
            # whatever the searched cells hold), so only there is the closest point's normal the sign
            need, Qc, fid, W, rmax = self._found
            ok = (fid >= 0) & (D[need] <= rmax)
            if ok.any():
                q = self.model.query
                neg = guard_side(q, self._P[need][ok], D[need][ok], fid[ok], W[ok]) < 0
                if neg.any():
                    DEP = np.zeros(D.shape)
                    k = np.nonzero(need.ravel())[0][ok][neg]
                    DEP.ravel()[k] = np.maximum(D.ravel()[k], 1e-12)
        # a centre in an occupied voxel with no surface within the first query's radius: asked within two cells;
        # none there = deep inside (refused: an occupied voxel holds points at most a cell outside the surface); a
        # negative sign = inside at that depth
        cand = self._inside & ~(D <= rmax)
        if cand.any():
            two = 2.0 * self.model.field.cell
            d2, _, f2, W2 = guard_closest(self.model.query, self._P[cand], two)
            sd = guard_side(self.model.query, self._P[cand], d2, f2, W2)
            hit[cand] = ~(np.abs(sd) <= two)
            ins = (np.abs(sd) <= two) & (sd < 0)
            if ins.any():
                DEP = np.zeros(D.shape) if DEP is None else DEP
                DEP[cand] = np.where(ins, np.maximum(-sd, 1e-12), 0.0)
        return hit.any(axis=1), DEP

    def pen_bound(self, tips, axes, h_max: Optional[float] = None) -> np.ndarray:
        """An upper bound (mm) of the exact penetration of the cutting part (the Cutter model: the ball, the flutes
        to the flute length with the model's radius per height) into the part, per pose, from a sphere chain at
        spacing <= h_max (default FINE_STEP_MM); inf for a cutting part inside the stone or the table (_deep). The
        bound exceeds the exact value by at most about h^2 / (8 (r - p)) for a penetration p at radius r."""
        tips, axes = np.atleast_2d(tips), np.atleast_2d(axes)
        if not len(tips):
            return np.full(0, -np.inf)
        return self._pen_bound(tips, axes, self.FINE_STEP_MM if h_max is None else h_max, None)

    def cutting_refused(self, tips, axes) -> np.ndarray:
        """True per pose where the cutting part may enter the part by more than ball_tol: today's reading over
        ball_tol, a cutting part inside the stone or the table, or the bound over ball_tol on the coarse chain and
        again on the fine chain. A pose that passes has an exact penetration of at most ball_tol (pen_bound), and
        every pose today's reading refuses is refused."""
        tips, axes = np.atleast_2d(tips), np.atleast_2d(axes)
        out = np.zeros(len(tips), bool)
        if not len(tips):
            return out
        tol = self.ball_tol
        t, rad = self._chain(self.CUTTING_STEP_MM)
        tb, rseg = self._bound_chain(self.CUTTING_STEP_MM)
        if len(t) == len(tb) and np.allclose(t, tb):
            # a ball or tapered ball: one query for today's reading and the coarse bound (a larger query radius only
            # finds nearer triangles, so today's reading never drops below what its own query gives)
            rn, hn, rq = self._bound_radii(tb, rseg, tol)
            D = self._distances(tips, axes, t, np.maximum(rad, rq))
            out |= np.where(np.isfinite(D), rad[None, :] - D, -np.inf).max(axis=1) > tol
            deep, DEP = self._deep(D, rn)
            coarse = np.where(deep, np.inf, self._bound(np.where(np.isfinite(D), D, rq[None, :]), t, rseg))
            if DEP is not None:              # a pose with an inside centre: refused when a centre's radius plus
                has = (DEP > 0).any(axis=1) & ~deep                 # depth is over tol, else measured on its own chain
                out |= has & (np.where(DEP > 0, self.profile(t)[None, :] + DEP, -np.inf).max(axis=1) > tol)
                coarse = np.where(has, np.inf, coarse)
            near = np.nonzero(~out & (coarse > tol))[0]
        else:
            out |= self.cutting_pen(tips, axes) > tol
            near = np.nonzero(~out)[0]
            if len(near):
                near = near[self._pen_bound(tips[near], axes[near], self.CUTTING_STEP_MM, tol) > tol]
        if len(near):
            out[near] = self._pen_bound(tips[near], axes[near], self.FINE_STEP_MM, tol) > tol
            self.fine_checks = getattr(self, "fine_checks", 0) + len(near)
        return out

    def in_collision(self, q, e1=None) -> bool:
        # no angle given: the part where the cell holds it (the table joint's angle, or where place_part put it);
        # an (E1, E2) pair on a two-axis positioner: the guard's angle is E2 (_axis_rows), the inner gets the pair
        ang, why = self._held_angle() if e1 is None else self._guard_angle(e1)
        if why:
            return self._refuse(why)
        if self.hits([q], [ang])[0]:
            return True
        from .planner import collides
        return collides(self.inner, q, e1)

    def in_collision_many(self, Q, e1=None, certify: bool = True) -> np.ndarray:
        from .planner import collides_many
        Q = np.asarray(Q, float).reshape(-1, self.robot.dof)
        if e1 is None:
            a0, why = self._held_angle()
            if why:
                return self._refuse(why, len(Q))
            rows, E = None, np.full(len(Q), a0)
        else:
            rows, E, why = self._axis_rows(e1, len(Q))
            if why:
                return self._refuse(why, len(Q))
        out = np.array(self.hits(Q, E), bool)
        rest = np.nonzero(~out)[0]
        if len(rest):
            out[rest] = collides_many(self.inner, Q[rest], None if rows is None else np.asarray(rows)[rest])
        return out
    def extra_swept(self, qa, qb, ea=None, eb=None) -> bool:
        """The cutter on the joint motion qa -> qb (table ea -> eb, linear), sampled at <= SWEPT_MM of tip travel and
        <= SWEPT_DEG of axis turn in the part frame (the table's turn included). Until 2026-11-17 this took at most
        60 samples, coarser than 1 mm on long motions."""
        ab, why = self._swept_angles(ea, eb)
        if why:
            return self._refuse(why)
        if bool(self.joint_moves_hit([qa], [qb], [ab[0]], [ab[1]])[0]):
            return True
        f = getattr(self.inner, "extra_swept", None)      # e.g. studio.stock_guard.StockGuard: the stone present
        # positioner fix 12: the inner guard gets the axis values as given ((E1, E2) pairs stay pairs)
        return bool(f(qa, qb, ea, eb)) if f is not None else False

    def _swept_angles(self, ea, eb):
        """((the guard's angle at the start, at the end), None) of a motion's axis values (None = the angle held; eb None
        = the start's), or (None, reason) (_axis_rows: an (E1, E2) pair gives E2 at the guard's tilt)."""
        a, why = self._held_angle() if ea is None else self._guard_angle(ea)
        b, why_b = (a, None) if eb is None else self._guard_angle(eb)
        return (None, why or why_b) if (why or why_b) else ((a, b), None)

    def _swept_rows(self, EA, EB, n):
        """(rows a, rows b, guard angles a, guard angles b, None) of a batch's axis values, or (..., reason)."""
        if EA is None:
            a0, why = self._held_angle()
            ra, ea = None, (None if why else np.full(n, a0))
        else:
            ra, ea, why = self._axis_rows(EA, n)
        if why:
            return None, None, None, None, why
        if EB is None:
            return ra, None, ea, ea, None
        rb, eb, why = self._axis_rows(EB, n)
        return ra, rb, ea, eb, why

    def in_collision_swept(self, qa, qb, ea=None, eb=None) -> bool:
        ab, why = self._swept_angles(ea, eb)
        if why:
            return self._refuse(why)
        if bool(self.joint_moves_hit([qa], [qb], [ab[0]], [ab[1]])[0]):      # the cutter; the inner backend's own below
            return True
        from .planner import collides_swept
        return collides_swept(self.inner, qa, qb, ea, eb)

    def in_collision_swept_many(self, A, B, EA=None, EB=None) -> np.ndarray:
        """in_collision_swept of every segment A[k] -> B[k]: the guard's own checks on all, the inner batch check
        only on the segments the guard passed (same verdicts as row by row). EA / EB: angles, or (E1, E2) pairs on a
        two-axis positioner (_axis_rows); the inner backend gets them as given."""
        A = np.asarray(A, float).reshape(-1, self.robot.dof)
        B = np.asarray(B, float).reshape(-1, self.robot.dof)
        n = len(A)
        out = np.zeros(n, bool)
        if not n:
            return out
        ra, rb, ea, eb, why = self._swept_rows(EA, EB, n)
        if why:
            return self._refuse(why, n)
        out[:] = np.asarray(self.joint_moves_hit(A, B, ea, eb), bool)
        rest = np.nonzero(~out)[0]
        if len(rest):
            many = getattr(self.inner, "in_collision_swept_many", None)
            if many is not None and EA is None and EB is None:
                out[rest] = np.asarray(many(A[rest], B[rest]), bool)
            else:
                from .planner import collides_swept
                out[rest] = [collides_swept(
                    self.inner, A[k], B[k], None if ra is None else ra[k], None if rb is None else rb[k]) for k in rest]
        return out

def link_guard(backend, robot, work, F, yaw0: float) -> Optional["CutterGuard"]:
    """The CutterGuard of the statue step generated last (its part model and cutter), around `backend`; None
    without a collision backend or a statue step. The guard checks the rigid bodies itself only when the backend's
    cell does not hold them (CutterGuard: which check rules)."""
    if backend is None or not getattr(backend, "checks_collision", False):
        return None                   # no collision checks: the guard entry is not read (side state stays exact)
    g = _LAST_STEP.get("guard")
    if g is None:
        return None
    hb = getattr(backend, "holds_cutter_body", None)
    in_cell = bool(hb()) if callable(hb) else False
    return CutterGuard(backend, robot, work, F, yaw0, _guard_model(g), _cutter_back(g["cutter"]), body=not in_cell)


ISSUES: List[dict] = []      # typed findings of the last solve_e1_cl calls (studio.program.expand takes them)


def take_issues() -> List[dict]:
    """The issues found since the last call (and forget them)."""
    out = list(ISSUES)
    ISSUES.clear()
    return out


def posted_chord_check(moves, spins) -> Optional[dict]:
    """The posted cutting moves against the part (statue.posted_chords): every straight move between two cut points
    as the controller runs it (tip on the line, orientation slerp with the chosen spins), the ball checked at as
    many equal fractions as the move's length needs (statue.chord_counts; at least a quarter, half and three
    quarters). A move whose ball enters the part by more than the step's chord tolerance is a
    CHORD_GOUGE issue (error: the program is not posted). Needs the step's ball (_finishing records it); None for a
    V tool or before any statue step."""
    c = _LAST_STEP.get("chord")
    if not c:
        return None
    from . import program
    n = len(moves)
    j = [k for k in range(n - 1) if moves[k][0] in CUT_KINDS and moves[k + 1][0] == "feed"]
    out = {"moves_checked": len(j), "tol_mm": c["tol"]}
    if not j:
        return dict(out, pen_max_mm=0.0, over_tol=0)
    P = np.array([np.asarray(m[1], float) for m in moves])
    A = np.array([np.asarray(m[2] if len(m) > 2 else [0.0, 0.0, 1.0], float) for m in moves])
    R = program.tool_poses(np.eye(4), P, A, np.asarray(spins, float))[:, :3, :3]   # part frame
    query = c["query"] if "query" in c else _guard_model(c).query
    pen, lift = S.posted_chords(query, P, R, c["off"], c["r"], np.asarray(j), tol=float(c["tol"]))
    over = pen > c["tol"] + 1e-6
    out.update(pen_max_mm=round(float(pen.max()), 4), over_tol=int(over.sum()),
               pen_p99_mm=round(float(np.percentile(pen, 99)), 4), lift_max_mm=round(float(lift.max()), 3),
               lift_over_tol=int((lift > c["tol"] + 1e-6).sum()))
    if over.any():
        ISSUES.append({"code": "CHORD_GOUGE", "severity": "error", "step": None,
                       "message": "{} posted cutting moves enter the part by more than the chord tolerance {:g} mm "
                                  "(deepest {:.3f} mm): refine the passes (chord_tol) before posting".format(
                                      int(over.sum()), c["tol"], float(pen.max())),
                       "value": float(pen.max()), "limit": float(c["tol"])})
    return out


def _frames(work, F, yaw0):
    c, s = math.cos(yaw0), math.sin(yaw0)
    Rz0 = np.eye(4)
    Rz0[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1.0]]
    return np.asarray(F, float)[:3, :3], np.asarray(work, float) @ Rz0 @ np.asarray(F, float)


END_LIFTS = (1.0, 1.5, 2.0, 3.0, 4.0, 6.0)      # retract end: factors of its distance along the axis from the cut
END_LIFT_MIN_MM = 5.0                           # the smallest retract distance tried (one link sample is 5 mm)
END_LIFT_MAX_MM = 90.0                          # no retract end lifted farther than this from its cut
ENTRY_MM = (2.0, 4.0, 8.0)                      # entry end: heights above the next cut along its axis (2 = as made)
END_JUMP_DEG = 10.0       # largest joint step from a cut to its link end (studio.program's limit for cut samples)


# Lead-out (2026-11-21, planner3 item 2). A V-tool trace cut can end with the tip in the part model (the tip rides the
# smoothed valley line; statue.cone_lift keeps the flank rings clear and lets the tip touch): measured on the head and
# fold, 10 pass ends with the tip 0.1 to 0.7 mm inside, refused by the link guard's bound at the cut pose itself. A
# retract that starts there fails at its first sample whatever its direction (the retract was the tool axis, 0 to 13
# deg off). A cone moved along its own axis away from the tip stays inside the cone it started from (its radius at a
# height is the cone's radius lower down), so leaving along the axis removes no stone the cut pose did not: the exit
# from such a cut is a feed move along the axis (a lead-out, posted as a cut) to the first length that the guard passes;
# the link (and the guard) start there. The guard and its tolerance are unchanged.
# Margin: the guard refuses a chain centre a hair inside the stone (its inside rule), and a tip that rides the valley
# line sits on the surface; the planned pose (IK, then FK) differs from the generated one by micrometres, so an end
# that passed here was refused there (5 of the 10 head and fold cases). An end counts as refused when the guard
# refuses it at the cut or LEAD_OUT_MARGIN_MM deeper along the axis, and a lead-out length must pass at its end and
# LEAD_OUT_MARGIN_MM short of it.
LEAD_OUT_MM = (0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
LEAD_OUT_MARGIN_MM = 0.1


def lead_outs(model, cutter, moves, ball_tol: float = 0.3, lengths=LEAD_OUT_MM, cut=CUT_KINDS,
              margin: float = LEAD_OUT_MARGIN_MM):
    """A lead-out after every cut that is followed by a non-cutting move and whose cutting part the link guard
    refuses at the cut pose or `margin` mm deeper along its axis (CutterGuard.cutting_refused, part frame): one feed
    move along the cut's tool axis to the first of `lengths` (mm) where the guard passes there and `margin` short of
    it, at the cut's table angle and with its attributes. Other cut ends are left as they are; an end with no passing
    length is left too (its link is then refused, counted). Returns (moves, report)."""
    rep = {"lead_outs": 0, "lead_out_mm_max": 0.0, "lead_outs_not_found": 0}
    ends = [k for k in range(len(moves) - 1) if moves[k][0] in cut and moves[k + 1][0] not in cut]
    if not ends:
        return list(moves), rep
    g = CutterGuard(None, None, np.eye(4), np.eye(4), 0.0, model, cutter, ball_tol=ball_tol, body=False)
    tips = np.array([np.asarray(moves[k][1], float) for k in ends])
    axes = np.array([np.asarray(moves[k][2] if len(moves[k]) > 2 else [0.0, 0.0, 1.0], float) for k in ends])
    axes = axes / np.maximum(np.linalg.norm(axes, axis=1, keepdims=True), 1e-12)
    L = np.asarray(lengths, float)
    add = {}
    need = g.cutting_refused(tips, axes) | g.cutting_refused(tips - axes * float(margin), axes)
    for j in np.nonzero(need)[0]:
        T = tips[j][None, :] + axes[j][None, :] * L[:, None]
        A = np.repeat(axes[j][None, :], len(L), axis=0)
        ok = ~g.cutting_refused(T, A) & ~g.cutting_refused(T - A * float(margin), A)
        if not ok.any():
            rep["lead_outs_not_found"] += 1
            continue
        i = int(np.argmax(ok))
        add[ends[j]] = (T[i], float(L[i]))
    out = []
    for k, m in enumerate(moves):
        out.append(m)
        if k in add:
            p, d = add[k]
            extra = tuple(dict(x) if isinstance(x, dict) else x for x in m[3:])
            out.append(("feed", p, np.asarray(m[2], float)) + extra)
            rep["lead_outs"] += 1
            rep["lead_out_mm_max"] = max(rep["lead_out_mm_max"], d)
    return out, rep


# Gouge check and lift of V-tool cuts (2026-11-21, planner4 item 1). Until now nothing checked a V-tool cut against
# the part: statue.cone_lift keeps 11 rings of the flank within 0.02 mm and lets the tip touch, and posted_chord_check
# covers balls only. Measured on the head and fold: 100 of 277 trace cut samples had the link guard's bound over 0.3
# mm (planner3). The rule here is the link guard's own (CutterGuard.cutting_refused at ball_tol, the same 0.3 mm): a
# cut sample it refuses is lifted along its own tool axis to the smallest lift that passes. Nothing is loosened; the
# trace cuts shallower there. The lift is decided with the lead-out margin (pass at the lift and LEAD_OUT_MARGIN_MM
# deeper), because the planned pose differs from the generated one by micrometres. The straight move between two
# samples is checked at its middle (tip on the line, axis the mean); where the middle fails both ends rise.
TRACE_LIFT_LADDER_MM = (0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)   # search bracket; bisection refines inside it
TRACE_LIFT_RES_MM = 0.01          # the bisection stops at this bracket width (the passing end is taken)
TRACE_LIFT_MID_STEP_MM = 0.05     # rise of both ends of a move whose middle the guard refuses, per round
TRACE_LIFT_MID_ROUNDS = 60


def trace_gouge_lift(model, cutter, passes, ball_tol: float = 0.3, margin: float = LEAD_OUT_MARGIN_MM,
                     ladder=TRACE_LIFT_LADDER_MM):
    """Trace passes with no cut sample (and no middle of a cut move) the link guard refuses: each refused sample
    lifted along its tool axis to the smallest lift that passes at the lift and `margin` mm deeper (the first
    passing rung of `ladder`, then the flute length, then bisection to TRACE_LIFT_RES_MM); a sample with no passing
    lift up to the flute length is dropped and its pass split there, as is a move whose middle still fails. Returns
    (passes, report): samples checked and lifted, the lifts (max, median of the lifted, mean over all samples = the
    mean engraving depth lost), dropped samples and splits. The guard and its tolerance are the link guard's."""
    rep = {"gouge_checked": 0, "gouge_over_tol": 0, "gouge_lifted": 0, "gouge_lift_max_mm": 0.0,
           "gouge_lift_median_mm": 0.0, "gouge_depth_lost_mean_mm": 0.0, "gouge_mid_raised": 0, "gouge_dropped": 0,
           "gouge_splits": 0, "gouge_tol_mm": float(ball_tol)}
    passes = list(passes)
    if not passes:
        return passes, rep
    g = CutterGuard(None, None, np.eye(4), np.eye(4), 0.0, model, cutter, ball_tol=ball_tol, body=False)
    mg = float(margin)

    def refused(T, A):
        if not len(T):
            return np.zeros(0, bool)
        return g.cutting_refused(T, A) | g.cutting_refused(T - A * mg, A)

    n_of = [len(p.tips) for p in passes]
    T0 = np.vstack([np.asarray(p.tips, float) for p in passes])
    A = np.vstack([np.asarray(p.axes, float) for p in passes])
    A = A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)
    N = len(T0)
    rep["gouge_checked"] = N
    lift = np.zeros(N)
    alive = np.ones(N, bool)
    rep["gouge_over_tol"] = int(g.cutting_refused(T0, A).sum())           # the finding, without the margin

    def raise_to_pass(idx):
        """Smallest passing lift at or above lift[idx] for the samples idx (they are refused there)."""
        idx = np.asarray(idx, np.int64)
        if not len(idx):
            return
        base = lift[idx].copy()
        top = max(float(cutter.flute), float(ladder[-1]))
        rungs = [float(x) for x in ladder if x < top] + [top]
        lo, hi = np.zeros(len(idx)), np.full(len(idx), np.nan)
        open_ = np.ones(len(idx), bool)
        for x in rungs:
            j = np.nonzero(open_)[0]
            if not len(j):
                break
            ok = ~refused(T0[idx[j]] + A[idx[j]] * (base[j] + x)[:, None], A[idx[j]])
            hi[j[ok]] = x
            lo[j[~ok]] = x
            open_[j[ok]] = False
        alive[idx[open_]] = False                                # no passing lift up to the flute length
        j = np.nonzero(~open_)[0]
        lo_j, hi_j = lo[j], hi[j]
        while len(j) and float(np.max(hi_j - lo_j)) > TRACE_LIFT_RES_MM:
            mid = 0.5 * (lo_j + hi_j)
            ok = ~refused(T0[idx[j]] + A[idx[j]] * (base[j] + mid)[:, None], A[idx[j]])
            hi_j = np.where(ok, mid, hi_j)
            lo_j = np.where(ok, lo_j, mid)
        lift[idx[j]] = base[j] + hi_j

    raise_to_pass(np.nonzero(refused(T0, A))[0])
    # the middle of each cut move (consecutive samples of one pass, both kept)
    start = np.cumsum([0] + n_of[:-1])
    seg = np.concatenate([np.arange(s, s + n - 1) for s, n in zip(start, n_of)]) if N > len(passes) else \
        np.zeros(0, np.int64)
    mid_bad = np.zeros(len(seg), bool)
    raised = np.zeros(N, bool)
    for _ in range(TRACE_LIFT_MID_ROUNDS):
        s = seg[alive[seg] & alive[seg + 1]] if len(seg) else seg
        if not len(s):
            break
        Tl = T0 + A * lift[:, None]
        Am = A[s] + A[s + 1]
        Am = Am / np.maximum(np.linalg.norm(Am, axis=1, keepdims=True), 1e-12)
        bad = refused(0.5 * (Tl[s] + Tl[s + 1]), Am)
        if not bad.any():
            break
        up = np.unique(np.r_[s[bad], s[bad] + 1])
        lift[up] += TRACE_LIFT_MID_STEP_MM
        raised[up] = True
        again = up[refused(T0[up] + A[up] * lift[up][:, None], A[up])]     # a raised end the guard now refuses
        raise_to_pass(again)
    Tl = T0 + A * lift[:, None]
    alive &= ~refused(Tl, A)                                     # never post a sample the guard refuses
    if len(seg):
        Am = A[seg] + A[seg + 1]
        Am = Am / np.maximum(np.linalg.norm(Am, axis=1, keepdims=True), 1e-12)
        both = alive[seg] & alive[seg + 1]
        mid_bad[both] = refused(0.5 * (Tl[seg[both]] + Tl[seg[both] + 1]), Am[both])
    cut_after = np.zeros(N, bool)                                # a split after this sample
    cut_after[seg[mid_bad]] = True
    out = []
    for p, s, n in zip(passes, start, n_of):
        a = None
        runs = []
        for k in range(s, s + n):
            if alive[k]:
                a = k if a is None else a
                if cut_after[k] or k == s + n - 1 or not alive[k + 1]:
                    runs.append((a, k))
                    a = None
        if len(runs) == 1 and runs[0] == (s, s + n - 1) and not lift[s:s + n].any():
            out.append(p)                                         # untouched: the same object
            continue
        rep["gouge_splits"] += max(len(runs) - 1, 0)
        for a, b in runs:
            if b - a < 1:
                rep["gouge_dropped"] += 1                         # a single point is no cut
                alive[a] = False
                continue
            sl = slice(a - s, b - s + 1)
            tips = Tl[a:b + 1].copy()
            out.append(S.Pass(tips, np.asarray(p.axes, float)[sl].copy(), tips.copy(), p.family, False,
                              None if p.gap is None else np.asarray(p.gap)[sl].copy()))
    rep["gouge_dropped"] = int((~alive).sum())
    up = alive & (lift > 0)
    rep["gouge_lifted"] = int(up.sum())
    rep["gouge_mid_raised"] = int((raised & alive).sum())
    if up.any():
        rep["gouge_lift_max_mm"] = round(float(lift[up].max()), 3)
        rep["gouge_lift_median_mm"] = round(float(np.median(lift[up])), 3)
    if alive.any():
        rep["gouge_depth_lost_mean_mm"] = round(float(lift[alive].sum() / alive.sum()), 4)
    return out, rep


def posted_cone_check(moves, ball_tol: float = 0.3) -> Optional[dict]:
    """The posted V-tool cuts against the part: every cut sample (kinds CUT_KINDS, part frame) with the link guard's
    rule (CutterGuard.cutting_refused at ball_tol, no margin). A refused sample is a CUT_GOUGE issue (error: the
    program is not posted). None unless the step generated last used a V tool (kind "cone")."""
    gd = _LAST_STEP.get("guard")
    if not gd or (gd.get("cutter") or {}).get("kind") != "cone":
        return None
    k = [j for j, m in enumerate(moves) if m[0] in CUT_KINDS]
    out = {"samples_checked": len(k), "tol_mm": float(ball_tol), "over_tol": 0}
    if not k:
        return out
    g = CutterGuard(None, None, np.eye(4), np.eye(4), 0.0, _guard_model(gd), _cutter_back(gd["cutter"]),
                    ball_tol=ball_tol, body=False)
    T = np.array([np.asarray(moves[j][1], float) for j in k])
    A = np.array([np.asarray(moves[j][2] if len(moves[j]) > 2 else [0.0, 0.0, 1.0], float) for j in k])
    A = A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)
    bad = g.cutting_refused(T, A)
    out["over_tol"] = int(bad.sum())
    if bad.any():
        pb = g.pen_bound(T[bad], A[bad])
        fin = pb[np.isfinite(pb)]
        out["bound_max_mm"] = round(float(fin.max()), 3) if len(fin) else None
        ISSUES.append({"code": "CUT_GOUGE", "severity": "error", "step": None,
                       "message": "{} of {} posted V-tool cut samples enter the part by more than {:g} mm (link "
                                  "guard rule; first at sample {}): lift the trace (gouge_lift) before posting".format(
                                      int(bad.sum()), len(k), float(ball_tol), int(np.asarray(k)[bad][0])),
                       "value": float(fin.max()) if len(fin) else float("inf"), "limit": float(ball_tol)})
    return out


def note_link_ends(rep: dict) -> None:
    """The link-end counts of fix_link_ends in the report of the step generated last (REPORTS, side state)."""
    key = _LAST_STEP.get("key")
    if key and key in REPORTS:
        REPORTS[key]["link_ends"] = dict(rep)


def fix_link_ends(robot, guard, work, F, yaw0, moves, qs, oks, spins, e_deg, lim, cut=CUT_KINDS, floor_z=1.0,
                  repair=None):
    """The ends of the links the generator made, checked before a link is planned from them (studio.program
    _plan_cl, statue steps). Each non-cutting span between two cuts starts at its first sample after the cut (on
    the retract along the tool axis) and ends at its last sample before the next cut (the entry above it); the link
    planner plans the span between those two configurations and cannot move them. An end is accepted when it is
    reached (ok), its joints are within `lim` of its cut's joints, and neither the cutter's cutting part (guard,
    exact) nor the cell (guard.inner: the arm, the spindle and, when the cell holds them, the shank, holder and
    extension) meets anything, at the end and on the straight move from its cut. Otherwise the end is solved again
    from the cut's joints with the cut's spin: the retract end lifted along the cut's axis (END_LIFTS of its
    distance, at least END_LIFT_MIN_MM, at most END_LIFT_MAX_MM), the entry end at ENTRY_MM above the cut. The first
    clear candidate replaces the move, its joints and ok. An end with no clear candidate is left as it was (the link
    is then refused, an error, never posted) and counted. With `repair` (statue_repair.settings; None = off) the
    repair ladder is tried before an end is left: the same lifts with a spin about the tool axis, a tilt about the
    ball centre (ball tools), or a small change of the table angle; a candidate passes the same check as any other
    (state_bad below, unchanged). The end is placed from the cut as the arm holds it
    (forward kinematics of its joints): on its tool axis, in its orientation and at its table angle. Returns
    (changed indices, report, {index: the changed end's tool pose})."""
    from .planner import pruned_wraps
    n = len(moves)
    iscut = [m[0] in cut for m in moves]
    limits = np.c_[robot.lower, robot.upper]
    Fr, wk = _frames(work, F, yaw0)
    rep = {"ends_checked": 0, "ends_bad": 0, "ends_fixed": 0, "ends_unfixed": 0, "ends_held": 0,
           "ends_contact": 0, "ends_jump": 0, "ends_limits": 0}
    cand = {"ik": 0, "floor": 0, "jump": 0, "limits": 0, "contact_cutter": 0, "contact_cell": 0, "contact_swept": 0}
    # the wrist limit in force on the step (the cable allowance, studio.posture.limited_robot): an end outside it
    # is solved again too (the link planner refuses a link that starts or ends outside it)
    from .analytic_ik import wrist_sum_bad
    ws_ = getattr(robot, "wrist_sum", None)
    changed = []
    poses_new: Dict[int, np.ndarray] = {}           # the posted tool pose of each changed end

    def state_bad(k, c, q):
        """'' when the end k at joints q is fine from its cut c, else why not."""
        e = math.radians(float(e_deg[k]))
        if float(np.max(np.abs(np.asarray(q) - np.asarray(qs[c])))) >= lim:
            return "jump"
        qa_ = np.asarray(q, float)
        if np.any(qa_ < limits[:, 0] - 1e-9) or np.any(qa_ > limits[:, 1] + 1e-9) or \
                (ws_ is not None and len(qa_) == 6 and bool(wrist_sum_bad(qa_[None], ws_)[0])):
            return "limits"
        if guard.hits([q], [e])[0]:
            return "contact_cutter"
        from .planner import collides
        if collides(guard.inner, q, e):
            return "contact_cell"
        ec = math.radians(float(e_deg[c]))
        if guard.in_collision_swept(qs[c], q, ec, e):
            return "contact_swept"
        return ""

    def fix(k, c, entry):
        rep["ends_checked"] += 1
        held = not oks[k]
        why = "held" if held else state_bad(k, c, qs[k])
        if not why:
            return
        rep["ends_bad"] += 1
        rep["ends_" + ("contact" if why.startswith("contact") else why)] += 1
        # the cut as the arm holds it (forward kinematics of its joints): its tool pose, and its tip (mm) and axis
        # in the part frame at its table angle; the end is put on that axis, in the cut's orientation and table angle
        qc = np.asarray(qs[c], float)
        ec = math.radians(float(e_deg[c]))
        Tc = np.asarray(robot.tcp(qc), float)
        tc, ac = guard._part_poses([qc], [ec])
        tip, ax = tc[0], ac[0]
        if entry:
            dists = ENTRY_MM
        else:
            d0 = max(float(np.dot(np.asarray(moves[k][1], float) - tip, ax)), END_LIFT_MIN_MM)
            dists = sorted({min(d0 * f, END_LIFT_MAX_MM) for f in END_LIFTS})
        extra = moves[k][3:] if len(moves[k]) > 3 else ()
        e_keep = e_deg[k]
        e_deg[k] = e_deg[c]                         # the end at its cut's table angle (as the generator made it)
        for d in dists:
            p = tip + ax * d
            if p[2] < floor_z:
                cand["floor"] += 1
                continue
            T = Tc.copy()
            T[:3, 3] = Tc[:3, 3] - Tc[:3, 2] * (d / 1000.0)     # tool z points from the flange to the tip
            qq, ok = robot.solve_pose(T, qc)
            if not ok:
                cand["ik"] += 1
                continue
            qq = pruned_wraps(qq, limits, qc)[0]
            bad = state_bad(k, c, qq)
            if bad:
                cand[bad] += 1
                continue
            moves[k], qs[k], oks[k] = (moves[k][0], p, ax) + tuple(extra), np.asarray(qq, float), True
            spins[k] = spins[c]
            poses_new[k] = T
            changed.append(k)
            rep["ends_fixed"] += 1
            return
        if repair and repair.get("ends", True):
            from . import statue_repair as RP
            cutter = getattr(guard, "cutter", None)
            ball = cutter is not None and cutter.kind in ("ball", "taper") and cutter.centre_offset() > 0
            off_m = (cutter.centre_offset() / 1000.0) if ball else 0.0
            base = guard._base()
            base_i = np.linalg.inv(base)
            tried = 0
            tr_ = _dec.Trial("reach.end_repair")
            for d in dists:
                T = Tc.copy()
                T[:3, 3] = Tc[:3, 3] - Tc[:3, 2] * (d / 1000.0)
                for rung, value, cands in RP.end_levels(T, off_m, repair, ball):
                    tr_.next("{}@{:g}:{:g}".format(rung, d, value))     # rung@lift:size, one label per arm
                    passing = []
                    for X, de in cands:
                        tried += 1
                        if de:
                            M = np.eye(4)
                            M[:3, :3] = Fr.T @ S.rot_z(float(de)) @ Fr
                            X = base @ M @ base_i @ X
                        qq, ok = robot.solve_pose(X, qc)
                        if not ok:
                            cand["ik"] += 1
                            continue
                        qq = pruned_wraps(qq, limits, qc)[0]
                        e_deg[k] = e_deg[c] + de
                        tp, ap = guard._part_poses([qq], [math.radians(float(e_deg[k]))])
                        if tp[0][2] < floor_z:
                            cand["floor"] += 1
                            continue
                        bad = state_bad(k, c, qq)
                        if bad:
                            cand[bad] += 1
                            continue
                        passing.append((np.asarray(qq, float), X, float(e_deg[k]), tp[0], ap[0]))
                    if passing:
                        qq, X, e_new, p, a = RP.pick(robot, passing, qc)
                        e_deg[k] = e_new
                        ex = tuple(extra)
                        if ex and isinstance(ex[0], dict) and "e1" in ex[0]:
                            ex = (dict(ex[0], e1=float(e_new)),) + ex[1:]
                        moves[k], qs[k], oks[k] = (moves[k][0], p, a) + ex, qq, True
                        spins[k] = spins[c]
                        poses_new[k] = robot.tcp(qq)
                        changed.append(k)
                        rep["ends_fixed"] += 1
                        rep["ends_repaired"] = rep.get("ends_repaired", 0) + 1
                        by = rep.setdefault("ends_by_rung", {})
                        by[rung] = by.get(rung, 0) + 1
                        lm, w = RP.margins(robot, qq)
                        rep.setdefault("repair_cases", []).append({
                            "kind": "entry end" if entry else "retract end", "index": int(k), "from": int(c),
                            "rung": rung, "value": float(value), "lift_mm": round(float(d), 1), "before": why,
                            "tip": [round(float(v), 2) for v in tip], "joint_limit_margin": round(lm, 4),
                            "wrist_sin_q5": round(w, 4), "candidates": tried,
                            "joint_step_deg": round(math.degrees(float(np.max(np.abs(qq - qc)))), 2)})
                        tr_.finish(True)
                        return
            tr_.finish(False)
        e_deg[k] = e_keep
        rep["ends_unfixed"] += 1

    k = 1
    while k < n:
        if iscut[k - 1] and not iscut[k]:
            g = k
            while g + 1 < n and not iscut[g + 1]:
                g += 1
            if g + 1 < n and g - k >= 1:
                before = len(changed)
                fix(k, k - 1, False)
                fix(g, g + 1, True)
                if len(changed) > before:
                    # the old straight samples between the ends no longer join them: the span is planned again
                    # (lithocam.linkplan) from the new start to the new goal
                    for j in range(k + 1, g + 1):
                        oks[j] = False
                    rep["spans_replanned"] = rep.get("spans_replanned", 0) + 1
            k = g + 1
        else:
            k += 1
    rep["candidates_failed"] = cand
    return changed, rep, poses_new


LINK_MOVE_JUMP_DEG = 10.0    # a straight link move whose arm joints change more than this is planned again (the limit
#                              studio.program puts on cut samples; a posted linear move is not a joint move)
SIM_STEP_DEG = 2.0           # studio.program.add samples a non-cutting move at <= this per joint and table


def link_spans(kinds, cut=CUT_KINDS):
    """[(s, g)]: the non-cutting runs between two cuts (s after a cut, g before the next), as studio.program
    _Links.spans finds them, single samples included (g == s)."""
    n = len(kinds)
    iscut = [k in cut for k in kinds]
    out = []
    k = 1
    while k < n:
        if iscut[k - 1] and not iscut[k]:
            g = k
            while g + 1 < n and not iscut[g + 1]:
                g += 1
            if g + 1 < n:
                out.append((k, g))
            k = g + 1
        else:
            k += 1
    return out


def check_link_moves(guard, kinds, qs, oks, e_rad, poses, cell=None, table_e1: bool = True, cut=CUT_KINDS,
                     jump_deg: float = LINK_MOVE_JUMP_DEG):
    """The motion between each two consecutive samples of every link span between two cuts, from the cut before it
    to its last sample (s - 1 -> s, ..., g - 1 -> g; the move into the next cut is a cut), checked before the links
    are planned (studio.program._plan_cl, statue steps). Until 2026-11-17 only the samples were checked: the posted
    straight move between two link samples, and the joint motion the expansion simulates between them (add(): <= 2
    deg per joint and table, the cell only), were not, and the cell allows the cutting part in the part
    (statue_fast3: 185 of 185 ok link samples with the ball or flutes over 0.3 mm in the part lay there).
    A move fails when
      - its arm joints change by more than jump_deg (a straight move the joints cannot follow as sampled);
      - the cutter meets the part on the posted straight move (poses: TCP linear, orientation slerp, table linear)
        or on the joint motion (guard.pose_moves_hit, guard.joint_moves_hit, <= 1 mm and 1 deg);
      - the cell (`cell`, the arm, spindle and cutter bodies) meets anything at the samples the expansion will add
        between the two (studio.program.add), the table angle passed when the table is E1 (table_e1).
    Spans whose inside already fails (planned again by lithocam.linkplan, which checks everything) are skipped. A
    failing move marks its later sample not ok: inside a span the link is then planned again. A failing first move
    (the retract from the cut) or a failing move of a one-sample span cannot be planned again (the link planner keeps
    a span's start): returned in `refuse` {s: reason}, the caller refuses that link. Returns (report, refuse)."""
    from .planner import collides_many
    lim = math.radians(jump_deg)
    two = math.radians(SIM_STEP_DEG)
    rep = {"moves_checked": 0, "jump": 0, "cutter_line": 0, "cutter_joint": 0, "cell": 0, "marked": 0,
           "refused_starts": 0}
    pairs = []
    for s, g in link_spans(kinds, cut):
        if g > s and not all(oks[j] for j in range(s + 1, g + 1)):
            continue                                      # planned again anyway
        for j in range(s, g + 1):
            if oks[j - 1] and oks[j]:
                pairs.append((j - 1, j, s, g))
    refuse = {}
    if not pairs:
        return rep, refuse
    a = np.array([p[0] for p in pairs])
    b = np.array([p[1] for p in pairs])
    Q = np.asarray(qs, float)
    E = np.asarray(e_rad, float)
    P = np.asarray(poses, float)
    rep["moves_checked"] = len(pairs)
    jump = np.max(np.abs(Q[b] - Q[a]), axis=1) > lim + 1e-12
    line = guard.pose_moves_hit(P[a], P[b], E[a], E[b])
    joint = guard.joint_moves_hit(Q[a], Q[b], E[a], E[b])
    cellhit = np.zeros(len(pairs), bool)
    if cell is not None and getattr(cell, "checks_collision", False):
        rows, X, Xe = [], [], []
        for r, (ia, ib) in enumerate(zip(a, b)):
            de = abs(float(E[ib] - E[ia])) if table_e1 else 0.0
            d = max(float(np.max(np.abs(Q[ib] - Q[ia]))), de)
            if d > two + 1e-9:
                n = int(math.ceil(d / two))
                for t in np.linspace(0, 1, n + 1)[1:-1]:
                    X.append(Q[ia] + (Q[ib] - Q[ia]) * t)
                    Xe.append(E[ia] + (E[ib] - E[ia]) * t)
                    rows.append(r)
        if X:
            h = collides_many(cell, np.asarray(X, float), np.asarray(Xe, float) if table_e1 else None)
            np.logical_or.at(cellhit, np.asarray(rows), np.asarray(h, bool))
        # the motion between the samples too (the continuous check, with the table angles when E1; fail closed without
        # one). Until 2026-12-06 the tilted and E1 statue steps ran the discrete samples only
        # (handoffs/tool_upright_fix4_audit.md, focus 2)
        from .program import _swept_pairs
        cellhit |= _swept_pairs(cell, Q[a], Q[b], E[a] if table_e1 else None, E[b] if table_e1 else None, True)
    bad = jump | line | joint | cellhit
    rep.update(jump=int(jump.sum()), cutter_line=int(line.sum()), cutter_joint=int(joint.sum()),
               cell=int(cellhit.sum()))
    for r in np.nonzero(bad)[0]:
        ia, ib, s, g = pairs[int(r)]
        why = ("a joint step of {:.1f} deg".format(math.degrees(float(np.max(np.abs(Q[ib] - Q[ia])))))
               if jump[r] else "the cutter in the part on the straight move" if line[r] else
               "the cutter in the part on the joint motion" if joint[r] else "a contact of the cell")
        if oks[ib]:
            oks[ib] = False
            rep["marked"] += 1
        if ib == s or g == s:
            if s not in refuse:
                refuse[s] = "the move from sample {} to {} (the retract from the cut{}) fails: {}".format(
                    ia, ib, "" if ib == s else ", a one-sample link", why)
                rep["refused_starts"] += 1
    return rep, refuse


def check_plain_moves(backend, kinds, qs, oks, e_rad, cut=CUT_KINDS, step_deg: float = 2.0):
    """The joint motion into every non-cutting sample of a statue step that has no cutter guard (a roughing setup),
    checked before the links are planned, as the expansion simulates it afterwards (studio.program add(): a joint
    move over step_deg is sampled every step_deg at most and each sample checked in the cell, at its table angle).
    A motion in contact inside a link marks its end sample (oks False, in place): the link planner plans that span.
    A motion in contact from a cut to its first sample after it (the exit: no link plan moves it) is returned, and
    so is an exit whose sample is not reached at all (held at the cut's joints: the link planner plans from it and
    never moves it, so it would be posted as not ok).
    Returns (samples marked, [index of the first non-cutting sample of each exit that is not valid])."""
    from .planner import collides_many
    n = len(kinds)
    if n < 2:
        return 0, []
    held = [j for j in range(1, n) if kinds[j] not in cut and kinds[j - 1] in cut and oks[j - 1] and not oks[j]]
    Q, E = np.asarray(qs, float).reshape(n, -1), np.asarray(e_rad, float).reshape(n)
    lim = math.radians(step_deg)
    X, Ex, own, js = [], [], [], []
    for j in range(1, n):
        if kinds[j] in cut or not (oks[j] and oks[j - 1]):
            continue
        js.append(j)
        jump = max(float(np.max(np.abs(Q[j] - Q[j - 1]))), abs(float(E[j] - E[j - 1])))
        if jump <= lim + 1e-9:
            continue
        ts = np.linspace(0.0, 1.0, int(math.ceil(jump / lim)) + 1)[1:-1]
        X.append(Q[j - 1][None] + (Q[j] - Q[j - 1])[None] * ts[:, None])
        Ex.append(E[j - 1] + (E[j] - E[j - 1]) * ts)
        own.append(np.full(len(ts), j))
    bad = set()
    if X:
        own = np.concatenate(own)
        hit = np.asarray(collides_many(backend, np.concatenate(X), np.concatenate(Ex)), bool)
        bad = {int(j) for j in own[hit]}
    if js and backend is not None and getattr(backend, "checks_collision", False):
        # every non-cutting motion between two samples on the continuous check, at its table angles (fail closed
        # without one; until 2026-12-06 the samples only, handoffs/tool_upright_fix4_audit.md, focus 2)
        from .program import _swept_pairs
        ja = np.asarray(js)
        tab = bool(getattr(backend, "table_axis", False))       # the angles as collides_many passes them
        sw = _swept_pairs(backend, Q[ja - 1], Q[ja], E[ja - 1] if tab else None, E[ja] if tab else None, True)
        bad |= {int(j) for j in ja[sw]}
    if not bad:
        return 0, held
    bad = sorted(bad)
    exits = sorted(set(held) | {j for j in bad if kinds[j - 1] in cut})
    marks = [j for j in bad if kinds[j - 1] not in cut]
    for j in marks:
        oks[j] = False
    return len(marks), exits


def drop_exit_runs(kinds, oks, exits, cut=CUT_KINDS):
    """keep (bool per move) and the number of posted cuts given up, for the exits `exits` (check_plain_moves) that
    are in contact: the run of cuts that ends at such an exit is left out (no cut is posted that the tool cannot
    leave), and the exit's sample is marked not reached (oks False, in place), so the moves around the run join
    into one link for the link planner, or fall to the step's ends."""
    keep = np.ones(len(kinds), bool)
    dropped = 0
    for s in exits:
        k = s - 1
        while k >= 0 and kinds[k] in cut:
            if keep[k] and oks[k]:
                dropped += 1
            keep[k] = False
            k -= 1
        oks[s] = False
    return keep, dropped


def _pose_of(m, e_deg, yaw0, Fr, wk, spin):
    """TCP pose of a part-frame move at table angle e_deg (as solve_e1_moves)."""
    from . import program
    M = Fr.T @ S.rot_z(float(e_deg) - math.degrees(yaw0)) @ Fr
    a = M @ np.asarray(m[2] if len(m) > 2 else [0.0, 0.0, 1.0], float)
    return program.tool_pose(wk, M @ np.asarray(m[1], float), a, spin)


EXIT_RETREATS = (0.5, 0.25, 0.125)     # parts of a retract's own length tried when the retract itself is not valid


def shorten_exits(robot, backend, work, F, yaw0, moves, qs, oks, chosen, e_deg, exits, lim, cut=CUT_KINDS,
                  step_deg: float = 2.0):
    """The first rung for an exit from a cut that is not valid (check_plain_moves: the motion to the retract is in
    contact, or the retract is not reached): the retract along the tool axis again, shorter (EXIT_RETREATS of its
    own length, the longest that passes). A shorter retract passes when its pose is solved from the cut's joints
    with every joint step under `lim` and on the straight line (as split_unfollowed solves a retract), is free of
    contact, and the joint motion to it is free at every `step_deg`. The move, its joints and its table angle (the
    cut's) are then replaced in place and the sample is reached; the non-cutting sample after it is marked not
    reached, so the link planner plans the way on from the new retract. Only a retract straight along the cut's
    tool axis with a non-cutting sample and a later cut after it is shortened (after the last cut of a step no link
    is planned, and a move that is not reached there is trimmed with its cuts).
    Returns the exits that are still not valid (their runs of cuts are left out, drop_exit_runs)."""
    from .planner import pruned_wraps, collides, collides_many
    limits = np.c_[robot.lower, robot.upper]
    Fr, wk = _frames(work, F, yaw0)
    n = len(moves)
    still = []
    for s in exits:
        k = s - 1
        done = False
        later_cut = any(moves[j][0] in cut for j in range(s + 1, n))
        if 0 <= k and moves[k][0] in cut and oks[k] and s + 1 < n and moves[s + 1][0] not in cut and later_cut:
            p0, p1 = np.asarray(moves[k][1], float), np.asarray(moves[s][1], float)
            ax = np.asarray(moves[k][2] if len(moves[k]) > 2 else [0.0, 0.0, 1.0], float)
            L = float(np.linalg.norm(p1 - p0))
            if L > 1e-9 and float(np.linalg.norm(np.cross(p1 - p0, ax))) <= 1e-6 * L and float((p1 - p0) @ ax) > 0:
                q0 = np.asarray(qs[k], float)
                e = float(e_deg[k])
                tr_ = _dec.Trial("reach.exit_retreat")
                for f in EXIT_RETREATS:
                    tr_.next("f{:g}".format(f))
                    mv = (moves[s][0], p0 + (p1 - p0) * f, ax) + tuple(moves[s][3:])
                    T = _pose_of(mv, e, yaw0, Fr, wk, chosen[k])
                    qq, good = robot.solve_pose(T, q0)
                    if not good:
                        continue
                    qq = pruned_wraps(qq, limits, q0)[0]
                    d = float(np.max(np.abs(qq - q0)))
                    if d >= lim:
                        continue
                    if d > math.radians(2.0):
                        a0 = robot.tcp(q0)[:3, 3]
                        dev = float(np.linalg.norm(robot.tcp(0.5 * (q0 + qq))[:3, 3] - 0.5 * (a0 + T[:3, 3])))
                        if dev >= 0.003 + 0.02 * float(np.linalg.norm(T[:3, 3] - a0)):
                            continue
                    er = math.radians(e)
                    if collides(backend, qq, er):
                        continue
                    if d > math.radians(step_deg) + 1e-9:
                        ts = np.linspace(0.0, 1.0, int(math.ceil(d / math.radians(step_deg))) + 1)[1:-1]
                        X = q0[None] + (qq - q0)[None] * ts[:, None]
                        if np.asarray(collides_many(backend, X, np.full(len(ts), er)), bool).any():
                            continue
                    moves[s], qs[s], oks[s], chosen[s], e_deg[s] = mv, qq, True, chosen[k], e
                    oks[s + 1] = False
                    done = True
                    break
                tr_.finish(done)
        if not done:
            still.append(s)
    return still


RETRACT_BACK = 12      # split_unfollowed: cuts given up, at most, to find one the tool can retract from


def split_unfollowed(robot, backend, work, F, yaw0, moves, qs, oks, chosen, e_deg, lim, clearance=15.0,
                     entry=2.0, floor_z=1.0):
    """No cut the arm cannot follow is posted. A cut move that is out of reach (its joints only held), or that the
    joints reach from the cut before only by a jump of more than `lim` (a wrist flip, a new configuration), would
    either drag the held tool through the stone while the table turns or post a joint jump as a cutting line. Such a
    pass is split: a retract along the tool axis after the last cut that follows, the unfollowed cuts left out
    (reported), then an approach, an entry and a plunge at the next cut that is reached, solved from its own joints.
    When no retract can be solved from that last cut, it is left out too and the retract is made from the cut
    before it (at most RETRACT_BACK cuts back; "reach_retract_back" counts them).
    The motion between the retract and the approach is left to the link planner (studio.program, lithocam.linkplan):
    a sample there that is not reached or jumps is marked, so the link is planned, never posted as a jump.
    Returns (moves, joints, ok, spin, table deg, report)."""
    from .planner import pruned_wraps, collides
    n = len(moves)
    limits = np.c_[robot.lower, robot.upper]
    Fr, wk = _frames(work, F, yaw0)
    iscut = [m[0] in CUT_KINDS for m in moves]

    def attrs(e):
        return {"e1": float(e)}

    def solve_near(m, e, spin, q0, need_linear=True):
        T = _pose_of(m, e, yaw0, Fr, wk, spin)
        qq, ok = robot.solve_pose(T, q0)
        if not ok:
            return None
        qq = pruned_wraps(qq, limits, q0)[0]
        if float(np.max(np.abs(qq - q0))) >= lim:
            return None
        if need_linear and float(np.max(np.abs(qq - q0))) > math.radians(2.0):
            p0 = robot.tcp(q0)[:3, 3]
            dev = float(np.linalg.norm(robot.tcp(0.5 * (q0 + qq))[:3, 3] - 0.5 * (p0 + T[:3, 3])))
            if dev >= 0.003 + 0.02 * float(np.linalg.norm(T[:3, 3] - p0)):
                return None
        if backend is not None and collides(backend, qq, math.radians(float(e))):
            return None
        return qq

    def lifted_point(m, dist):
        p = np.asarray(m[1], float) + S._away(m[2]) * dist
        if p[2] < floor_z:
            p = np.array([p[0], p[1], floor_z])
        return p

    from .causes import stone_guard as _sgf
    sg_ = _sgf(backend) if backend is not None else None
    cut_bad = set()
    if sg_ is not None and n >= 2:
        cand_k = [j for j in range(1, n)
                  if iscut[j] and oks[j - 1] and oks[j]
                  and float(np.max(np.abs(np.asarray(qs[j], float) - np.asarray(qs[j - 1], float)))) <= lim]
        if cand_k:
            pa = np.array([j - 1 for j in cand_k], int)
            pb = np.array(cand_k, int)
            Qa = np.asarray([qs[j] for j in pa], float)
            Qb = np.asarray([qs[j] for j in pb], float)
            Ea = np.radians(np.asarray([e_deg[j] for j in pa], float))
            Eb = np.radians(np.asarray([e_deg[j] for j in pb], float))
            Ta = np.asarray([_pose_of(moves[j], e_deg[j], yaw0, Fr, wk, chosen[j]) for j in pa], float)
            Tb = np.asarray([_pose_of(moves[j], e_deg[j], yaw0, Fr, wk, chosen[j]) for j in pb], float)
            hb = sg_.cut_moves_hit(Qa, Qb, Ea, Eb, Ta, Tb, endpoints_checked=True)
            cut_bad = {cand_k[r] for r in np.nonzero(hb)[0]}

    def cut_seg_bad(ma, qa, spa, ea_d, mb, qb, spb, eb_d) -> bool:
        if sg_ is None:
            return False
        Ta = _pose_of(ma, ea_d, yaw0, Fr, wk, spa)
        Tb = _pose_of(mb, eb_d, yaw0, Fr, wk, spb)
        return bool(sg_.cut_moves_hit(
            [qa], [qb], [math.radians(float(ea_d))], [math.radians(float(eb_d))], [Ta], [Tb],
            endpoints_checked=True)[0])

    def subdivide(a, m, qk, spin_k, ek, max_pieces=16):
        """Cut samples on the straight line from the cut a to the cut m, each solved from the one before, every
        joint step under lim (0.8 lim aimed) and on the line; None when the line cannot be followed so."""
        qa, ea, spin_a = a[1], float(a[4]), float(a[3])
        need = int(math.ceil(float(np.max(np.abs(np.asarray(qk) - qa))) / (0.8 * lim)))
        if need > max_pieces or need < 2:
            return None
        ta, tb = np.asarray(a[0][1], float), np.asarray(m[1], float)
        aa, ab = np.asarray(a[0][2], float), np.asarray(m[2], float)
        ds = math.remainder(float(spin_k) - spin_a, 2 * math.pi)
        got, qc = [], qa
        for j in range(1, need):
            t = j / need
            ax = aa * (1 - t) + ab * t
            ax = ax / max(float(np.linalg.norm(ax)), 1e-12)
            e = ea + (ek - ea) * t
            mj = ("feed", ta * (1 - t) + tb * t, ax, attrs(e))
            sp = spin_a + ds * t
            qj = solve_near(mj, e, sp, qc)
            if qj is None:
                return None
            got.append([mj, qj, True, sp, e])
            qc = qj
        if float(np.max(np.abs(np.asarray(qk) - qc))) >= lim:
            return None
        if sg_ is not None:
            chain = [a] + got + [[m, np.asarray(qk, float), True, float(spin_k), float(ek)]]
            Qa = np.asarray([c[1] for c in chain[:-1]], float)
            Qb = np.asarray([c[1] for c in chain[1:]], float)
            Ea = np.radians(np.asarray([c[4] for c in chain[:-1]], float))
            Eb = np.radians(np.asarray([c[4] for c in chain[1:]], float))
            Ta = np.asarray([_pose_of(c[0], c[4], yaw0, Fr, wk, c[3]) for c in chain[:-1]], float)
            Tb = np.asarray([_pose_of(c[0], c[4], yaw0, Fr, wk, c[3]) for c in chain[1:]], float)
            if sg_.cut_moves_hit(Qa, Qb, Ea, Eb, Ta, Tb, endpoints_checked=True).any():
                return None
        return got

    lo_guard: Dict[str, object] = {}

    def _split_lead_out(m):
        """The lead-out end (part frame, mm) at a split after the cut move m, or None: only for a V tool (the
        step's guard cutter a cone) whose cut pose the link guard refuses (lead_outs, the same rule as at pass
        ends; 2026-11-21)."""
        g = _LAST_STEP.get("guard")
        if not g or (g.get("cutter") or {}).get("kind") != "cone":
            return None
        if "g" not in lo_guard:
            lo_guard["g"] = (_guard_model(g), _cutter_back(g["cutter"]))
        model, cutter = lo_guard["g"]
        p, a = np.asarray(m[1], float), np.asarray(m[2] if len(m) > 2 else [0.0, 0.0, 1.0], float)
        mm, r = lead_outs(model, cutter, [("feed", p, a), ("rapid", p, a)])
        return mm[1][1] if r["lead_outs"] else None

    out = []                 # [move, q, ok, spin, e]
    rep = {"reach_dropped_points": 0, "reach_dropped_mm": 0.0, "reach_splits": 0, "reach_reentries": 0,
           "reach_link_marks": 0, "reach_subdivided": 0, "reach_lead_outs": 0, "reach_dropped_idx": [],
           "reach_retract_back": 0}
    lifted = False
    k = 0
    while k < n:
        m = moves[k]
        if not iscut[k]:
            out.append([m, qs[k], bool(oks[k]), chosen[k], float(e_deg[k])])
            lifted = False
            k += 1
            continue
        last_cut = bool(out) and out[-1][0][0] in CUT_KINDS
        if lifted:                                   # a retract stands: re-enter at the next cut that is reached
            if oks[k]:
                ent_m = ("rapid", lifted_point(m, entry), np.asarray(m[2], float), attrs(e_deg[k]))
                qe = solve_near(ent_m, e_deg[k], chosen[k], qs[k])
                if qe is not None and not cut_seg_bad(ent_m, qe, chosen[k], e_deg[k], m, qs[k], chosen[k], e_deg[k]):
                    app_m = ("rapid", lifted_point(m, clearance), np.asarray(m[2], float), attrs(e_deg[k]))
                    qa = solve_near(app_m, e_deg[k], chosen[k], qe)
                    out.append([app_m, qe if qa is None else qa, False, chosen[k], float(e_deg[k])])
                    out.append([ent_m, qe, True, chosen[k], float(e_deg[k])])
                    out.append([("plunge",) + tuple(m[1:]), qs[k], True, chosen[k], float(e_deg[k]), k])
                    rep["reach_reentries"] += 1
                    lifted = False
                    k += 1
                    continue
            rep["reach_dropped_points"] += 1
            rep["reach_dropped_idx"].append(k)
            rep["reach_dropped_mm"] += float(np.linalg.norm(np.asarray(m[1]) - np.asarray(moves[k - 1][1])))
            k += 1
            continue
        jump = bool(out) and float(np.max(np.abs(np.asarray(qs[k]) - out[-1][1]))) > lim
        seg_bad = False
        if oks[k] and not jump and out and sg_ is not None:
            prev = out[-1]
            if k > 0 and prev[0] is moves[k - 1] and np.array_equal(prev[1], qs[k - 1]) and \
                    float(prev[4]) == float(e_deg[k - 1]):
                seg_bad = k in cut_bad
            else:
                seg_bad = cut_seg_bad(prev[0], prev[1], prev[3], prev[4], m, qs[k], chosen[k], e_deg[k])
        if oks[k] and not jump and not seg_bad:
            out.append([m, qs[k], True, chosen[k], float(e_deg[k]), k])
            k += 1
            continue
        if oks[k] and jump and last_cut:
            # a fast wrist between two reached cuts: the straight cut between them, sampled finer, may be followed
            # in steps under the limit; then it is posted as those samples and the pass is not split
            sub = subdivide(out[-1], m, qs[k], chosen[k], float(e_deg[k]))
            if sub is not None:
                out.extend(sub)
                out.append([m, qs[k], True, chosen[k], float(e_deg[k]), k])
                rep["reach_subdivided"] += 1
                k += 1
                continue
        if oks[k] and jump and not last_cut and out:
            # the entry before this cut was solved in another configuration: solve it again from the cut
            qe = solve_near(out[-1][0], out[-1][4], chosen[k], qs[k])
            if qe is not None and not cut_seg_bad(out[-1][0], qe, chosen[k], out[-1][4], m, qs[k], chosen[k], e_deg[k]):
                out[-1][1], out[-1][2], out[-1][3] = qe, True, chosen[k]
                if len(out) > 1 and out[-2][0][0] not in CUT_KINDS:
                    out[-2][2] = False                 # the link up to the entry is planned again
                    rep["reach_link_marks"] += 1
                out.append([m, qs[k], True, chosen[k], float(e_deg[k]), k])
                k += 1
                continue
        if last_cut:                                # leave the cut after the last cut that follows
            a = out[-1]
            ret_m = ("rapid", lifted_point(a[0], clearance), np.asarray(a[0][2], float), attrs(a[4]))
            lo = _split_lead_out(a[0])              # a V tool whose tip ends in the part: leave along its axis
            if lo is not None:
                lm = ("feed", lo, np.asarray(a[0][2], float), attrs(a[4]))
                ql = solve_near(lm, a[4], a[3], a[1])
                if ql is not None and not cut_seg_bad(a[0], a[1], a[3], a[4], lm, ql, a[3], a[4]):
                    out.append([lm, ql, True, a[3], a[4]])
                    rep["reach_lead_outs"] += 1
                    a = out[-1]
            qr = solve_near(ret_m, a[4], a[3], a[1])
            back = 0
            while qr is None and lo is None and back < RETRACT_BACK and len(out) >= 2 and len(out[-1]) == 6 and \
                    out[-2][0][0] in CUT_KINDS:
                # no retract from this cut (out of reach, outside the limits or in contact): the tool could not
                # leave it, so the cut is not posted either; the retract is made from the cut before (2026-11-28)
                gone = out.pop()
                rep["reach_dropped_points"] += 1
                rep["reach_dropped_idx"].append(int(gone[5]))
                rep["reach_dropped_mm"] += float(np.linalg.norm(np.asarray(gone[0][1]) - np.asarray(out[-1][0][1])))
                rep["reach_retract_back"] += 1
                back += 1
                a = out[-1]
                ret_m = ("rapid", lifted_point(a[0], clearance), np.asarray(a[0][2], float), attrs(a[4]))
                qr = solve_near(ret_m, a[4], a[3], a[1])
            out.append([ret_m, a[1] if qr is None else qr, qr is not None, a[3], a[4]])
            rep["reach_splits"] += 1
            lifted = True
            continue                                # k again, now as a re-entry candidate
        # a cut right after an approach that the arm cannot follow: leave it out, re-enter further on
        rep["reach_splits"] += 1
        lifted = True
    # links: a non-cut sample that is held (not reached) or jumps is marked, so the link planner plans the span
    for j in range(1, len(out)):
        if out[j][0][0] in CUT_KINDS:
            continue
        jump = float(np.max(np.abs(out[j][1] - out[j - 1][1]))) > lim
        if not jump:
            continue
        if out[j - 1][0][0] in CUT_KINDS:          # the retract after a cut: from the cut's joints
            qr = solve_near(out[j][0], out[j][4], out[j - 1][3], out[j - 1][1])
            if qr is not None:
                out[j][1], out[j][2] = qr, True
                continue
            out[j][1], out[j][2] = out[j - 1][1].copy(), False
            if j + 1 < len(out) and out[j + 1][0][0] not in CUT_KINDS:
                out[j + 1][2] = False
            rep["reach_link_marks"] += 1
            continue
        if out[j][2]:
            out[j][2] = False
            rep["reach_link_marks"] += 1
    rep["reach_dropped_mm"] = round(rep["reach_dropped_mm"], 1)
    return ([o[0] for o in out], [o[1] for o in out], [o[2] for o in out], [o[3] for o in out],
            [o[4] for o in out], rep)


def _chain_starts(moves) -> List[int]:
    """Where a pass's chain of moves begins: the first link move after a cut (and move 0). A chain is the link to a
    pass, its approach, plunge and cuts."""
    out = [0]
    for k in range(1, len(moves)):
        if moves[k][0] == "rapid" and moves[k - 1][0] != "rapid":
            out.append(k)
    return out


def _solve_bounded(robot, wk, moves, q, spins, max_jump_deg: float = 20.0):
    """Damped least squares along the moves, chain by chain (a chain is a link and the pass it leads to). Inside a
    chain each move follows from the one before: the spin of the move before or its neighbours, within
    `max_jump_deg` per joint, the nearest wind of each joint, and the joint path between the two samples on the
    straight line (3 mm plus 2 % of the step), since links post as linear moves. When a chain cannot be followed
    from where the arm is, its first unsolved move is tried with every spin, from the present joints and from seeded
    restarts, and the start that carries furthest is kept; if that start is not a linear move from the present
    joints (a reconfiguration) it is marked not reachable, and it is taken only when the joint move to it keeps the
    tool above the table. Unsolved moves hold the joints and are marked. Returns (joints, ok, spin)."""
    from . import program
    from .planner import pruned_wraps
    q = np.asarray(q, float)
    n, ns = len(moves), len(spins)
    lim = math.radians(max_jump_deg)
    limits = np.c_[robot.lower, robot.upper]
    Wi = np.linalg.inv(wk)
    poses = {}

    def pose(k, c):
        if (k, c) not in poses:
            poses[(k, c)] = program.tool_pose(wk, moves[k][1], moves[k][2], spins[c])
        return poses[(k, c)]

    def linear(q0, q1, T1):
        jump = float(np.max(np.abs(q1 - q0)))
        if jump >= lim:
            return False
        if jump < math.radians(2.0):
            return True
        p0 = robot.tcp(q0)[:3, 3]
        dev = float(np.linalg.norm(robot.tcp(0.5 * (q0 + q1))[:3, 3] - 0.5 * (p0 + T1[:3, 3])))
        return dev < 0.003 + 0.02 * float(np.linalg.norm(T1[:3, 3] - p0))

    def above_table(q0, q1):
        return all((Wi @ robot.tcp(q0 + (q1 - q0) * t))[2, 3] > 0.0 for t in (0.25, 0.5, 0.75))

    def follow(i0, i1, q0, c0):
        """Moves i0..i1-1 that follow linearly from (q0, c0): list of (q, c)."""
        out = []
        qc, cc = q0, c0
        for k in range(i0, i1):
            got = None
            for c in (cc, (cc + 1) % ns, (cc - 1) % ns)[:min(3, ns)]:
                T = pose(k, c)
                qq, ok = robot.solve_pose(T, qc)
                if not ok:
                    continue
                qq = pruned_wraps(qq, limits, qc)[0]
                if linear(qc, qq, T):
                    got = (qq, c)
                    break
            if got is None:
                break
            qc, cc = got
            out.append(got)
        return out

    def starts(k, q0):
        """Candidate joints for move k, every spin: from the present joints, else seeded restarts."""
        out = []
        for c in range(ns):
            qq, ok = robot.solve_pose(pose(k, c), q0)
            if ok:
                out.append((pruned_wraps(qq, limits, q0)[0], c))
        if not out:                         # nothing near the present joints: two seeded restarts
            for c in sorted({0, ns // 2}):
                qq, ok = program.solve_start(robot, pose(k, c), q0, tries=2)
                if ok:
                    out.append((pruned_wraps(qq, limits, q0)[0], c))
        return out

    qs, oks, chosen = [None] * n, [False] * n, [spins[0]] * n
    c_now = 0
    bounds = _chain_starts(moves) + [n]
    first = True
    hopeless = 0                       # after a restart search found nothing, the next moves skip it
    for a, b in zip(bounds[:-1], bounds[1:]):
        k = a
        while k < b:
            run = [] if first else follow(k, b, q, c_now)
            if len(run) < b - k and hopeless == 0:
                best, best_ok = run, True
                for qq, c in starts(k, q):
                    ok0 = (not first) and linear(q, qq, pose(k, c))
                    if not first and not ok0 and not above_table(q, qq):
                        continue
                    cand = [(qq, c)] + follow(k + 1, b, qq, c)
                    better = len(cand) > len(best) or (len(cand) == len(best) and ok0 and not best_ok)
                    if better:
                        best, best_ok = cand, ok0 or first
                    if len(cand) == b - k and ok0:
                        break
                if best is not run:
                    if not best:
                        hopeless = 20
                    run = best
                    for j, (qq, c) in enumerate(run):
                        qs[k + j], chosen[k + j], oks[k + j] = qq, spins[c], (j > 0 or best_ok)
                    if run:
                        q, c_now = run[-1]
                    k += len(run)
                    first = False
                    if k < b:                   # the move that could not be reached: hold the joints
                        qs[k], oks[k], chosen[k] = q, False, spins[c_now]
                        k += 1
                    continue
            hopeless = max(hopeless - len(run) - 1, 0)
            for j, (qq, c) in enumerate(run):
                qs[k + j], chosen[k + j], oks[k + j] = qq, spins[c], True
            if run:
                q, c_now = run[-1]
            k += len(run)
            first = False
            if k < b:
                qs[k], oks[k], chosen[k] = q, False, spins[c_now]
                k += 1
    qs = [q if v is None else v for v in qs]
    return qs, oks, chosen
