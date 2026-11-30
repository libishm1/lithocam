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

import hashlib
import importlib.util
import json
import math
import os
import time
import weakref
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from .. import statue as S
from ..sdfstock import SdfStock
from . import cam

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
    """[size, time] of a file a plan depends on ([] without one)."""
    if not path:
        return []
    try:
        st = Path(path).stat()
        return [int(st.st_size), int(st.st_mtime_ns)]
    except OSError:
        return [path]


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
    cached on the path, its size and time stamp."""
    f = Path(path)
    if not f.is_file():
        raise ValueError("statue step: the reference mesh '{}' is not a file".format(path))
    st = f.stat()
    k = _key("refmodel", str(f.resolve()), int(st.st_size), int(st.st_mtime_ns), list(args))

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


SETUP_OPTIONS = ("floor", "stepdown")      # the options a setup of the roughing chain may state, in their text order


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
    """'table,tilt; table,tilt,floor=<file>#<sha256>,stepdown=<mm>; ...' (deg) -> one tuple per setup: (table,
    tilt), or (table, tilt, (("floor", "<file>#<sha256>"), ("stepdown", mm))) holding the options the setup states
    (SETUP_OPTIONS order). floor: a height map in the setup frame the tool tip never goes under (statue.Floor,
    statue.rough_setup); stepdown: this setup's own, in place of the step's. The tuples are plain data: the chain's
    cache key and the roughing record read them as they are."""
    out = []
    for s in str(text or "").replace("\n", ";").split(";"):
        if not s.strip():
            continue
        parts = [x.strip() for x in s.split(",")]
        if len(parts) < 2 or any("=" in x for x in parts[:2]) or any("=" not in x for x in parts[2:]):
            raise ValueError("a setup is 'table_deg,tilt_deg' with the options 'floor=<file>#<sha256>' and "
                             "'stepdown=<mm>' after it (got '{}')".format(s.strip()))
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
                if not (math.isfinite(x) and x > 0):
                    raise ValueError("a setup's stepdown is a length over 0 mm (got '{}')".format(val))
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
        if "stepdown" in opt:
            t += ",stepdown={!r}".format(float(opt["stepdown"]))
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
def _rough_chain(tris, tool, stock, setups, stepdown, stepover, allowance, cell, spindle, table_radius,
                 table_height, clearance, stock_cell, facing_deg, blank=""):
    mk, (V, F) = _mesh(tris)
    k = _key("rough", mk, stock, setups, stepdown, stepover, allowance, cell, spindle, table_radius, table_height,
             clearance, stock_cell, facing_deg, getattr(tool, "id", ""), float(tool.diameter), str(blank or ""))
    # the floors the setups name (their file and hash are in `setups`, so in the key above): read and checked on
    # every call, also when the chain is in the cache, so a missing or changed file is an error at once
    floors = {j: load_floor(dict(su[2])["floor"]) for j, su in enumerate(setups)
              if len(su) > 2 and "floor" in dict(su[2])}

    def run():
        cutter = S.cutter_from_tool(tool, _spindle(spindle))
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
        for j, s_ in enumerate(setups):
            tb, tl = float(s_[0]), float(s_[1])
            opt = dict(s_[2]) if len(s_) > 2 else {}
            ax = S.facing_axis(tb, tl, float(facing_deg))
            su = S.Setup(tb, tl, ax, S.frame_z(ax))
            out.append(S.rough_setup(V, F, su, st, cutter, float(opt.get("stepdown", stepdown)), float(stepover),
                                     float(allowance), float(clearance), float(cell or sc), obst, q, part_field=fld,
                                     floor=floors.get(j)))
        part_occ = S.occupancy(V, F, st.origin, st.cell, st.shape)
        left = (st.sdf < 0) & ~part_occ
        return {"results": out, "stock_before_mm3": v0, "stock_after_mm3": st.volume(),
                "leftover_outside_part_mm3": float(left.sum()) * st.cell ** 3,
                "part_mm3": float(part_occ.sum()) * st.cell ** 3, "stock": st}
    return _cached(k, run)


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


# ---------------------------------------------------------------- the roughing cuts as posted
# What a planned roughing step posts of its cuts, by position (planner round 10 stage 2). The stone model credits a
# roughing cut only when it is in this list (studio.stock_guard.swept_of), and tools/rough_close.py takes out of the
# next plan the generated cuts that are not. A cut counts from positive evidence alone: a tool tip the plan reaches,
# on the line of a generated row at its level. Whatever the planner dropped, trimmed, refused or marked, at whatever
# stage, is simply not in the list.
ROUGH_ON_ROW_MM = 1e-4        # a posted tip is on a generated row line and level within this (the posted tips are the
#                              generated points and points on the straight line between them; a numerical value)
ROUGH_CUT_JUMP_DEG = 10.0     # studio.program add() marks a cut sample after a larger joint step unreachable


def rough_posted(moves, qs, oks, jump_deg: float = ROUGH_CUT_JUMP_DEG) -> List[list]:
    """The cuts a planned statue step posts, as straight pieces [x0, y0, z0, x1, y1, z1] (tool tip, part frame, mm,
    rounded to 1e-6): every "feed" move whose two ends are reached and whose joints follow it (no joint step over
    jump_deg), and every reached end of a feed or plunge that no such move holds, as a piece of no length. Moves
    one after the other on one line are joined. `moves`, `qs`, `oks`: the plan's moves as posted (kind, tip, ...),
    their joints and whether each is reached (after the links are planned)."""
    n = len(moves)
    lim = math.radians(jump_deg)
    P = [np.asarray(m[1], float) for m in moves]
    oks = [bool(v) for v in oks]
    for k in range(1, n):           # a cut sample the joints reach only by a jump is not reached (program add())
        if moves[k][0] in CUT_KINDS and oks[k] and \
                float(np.max(np.abs(np.asarray(qs[k], float) - np.asarray(qs[k - 1], float)))) > lim:
            oks[k] = False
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
    if getattr(pl, "done", False) or not moves or len(getattr(pl, "qs", [])) != len(moves):
        return out
    qs, oks = list(pl.qs), [bool(v) for v in pl.oks]
    n = len(moves)
    iscut = [m[0] in CUT_KINDS for m in moves]
    out["posted"] = rough_posted(moves, qs, oks)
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
              "statue_trace": statue_trace}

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
    moves, qs2, oks2, ch2, e2, rep = split_unfollowed(robot, backend if coll else None, work, F, yaw0, list(rmoves),
                                                      [np.asarray(v, float) for v in qs], list(oks), list(chosen),
                                                      e1d.copy(), lim, clearance)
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
    got = causes.first_causes(robot, backend, work, F, yaw0, spins, rmoves, e_deg, drop, branches=br,
                              table_window=tw, max_step_deg=max_step_deg)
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
        return getattr(self.inner, name)

    @property
    def checks_collision(self):
        return True

    def place_part(self, work, yaw: float):
        """The inner backend's place_part, and the angle is remembered: a check without an angle (in_collision(q))
        turns the part where the cell has it, not to the step's angle (2026-11-17: linkplan places a fixed-table
        part per sample and asks in_collision(q))."""
        self._placed_yaw = float(yaw)
        f = getattr(self.inner, "place_part", None)
        if f is not None:
            f(work, yaw)

    def _angle_now(self) -> float:
        """The table angle the cell holds now: the table joint's (table_axis) or the last place_part's, else the
        step's."""
        if getattr(self.inner, "table_axis", False) and getattr(self.inner, "e1", None) is not None:
            return float(self.inner.e1)
        return self.yaw0 if self._placed_yaw is None else self._placed_yaw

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

    def _moves_hit(self, poses_at, m: int) -> np.ndarray:
        """True per motion j < m where the cutter meets the part anywhere on it. poses_at(j, t) -> (tips mm, axes) in
        the part frame for motion indices j and parameters t in [0, 1]. Each motion is sampled until no two
        neighbouring samples are more than SWEPT_MM apart (tip) or SWEPT_DEG (axis); a motion that would need more
        than SWEPT_MAX samples is answered as a contact (never assumed free)."""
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
            jj = np.repeat(idx, cnt)
            off = np.repeat(np.cumsum(cnt) - cnt, cnt)
            t = (np.arange(int(cnt.sum())) - off) / np.repeat(n[idx], cnt)
            tips, axes = poses_at(jj, t)
            gap = np.linalg.norm(np.diff(tips, axis=0), axis=1)
            ang = np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", axes[:-1], axes[1:]), -1.0, 1.0)))
            same = jj[1:] == jj[:-1]
            need = np.zeros(m)
            np.maximum.at(need, jj[1:][same], np.maximum(gap[same] / self.SWEPT_MM, ang[same] / self.SWEPT_DEG))
            fine = need[idx] <= 1.0 + 1e-9
            if fine.all():
                # sampled finely enough: the cutter at every sample (in chunks: the sphere arrays are large)
                hit = np.zeros(len(jj), bool)
                for a in range(0, len(jj), 50000):
                    hit[a:a + 50000] = self._hits_at(tips[a:a + 50000], axes[a:a + 50000])
                np.logical_or.at(out, jj, hit)
                live[idx] = False
                break
            # the coarse ones again with more samples (the fine ones keep theirs: they are checked in a later round)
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
        # no angle given: the part where the cell holds it (the table joint's angle, or where place_part put it)
        if self.hits([q], [self._angle_now() if e1 is None else e1])[0]:
            return True
        from .planner import collides
        return collides(self.inner, q, e1)

    def extra_swept(self, qa, qb, ea=None, eb=None) -> bool:
        """The cutter on the joint motion qa -> qb (table ea -> eb, linear), sampled at <= SWEPT_MM of tip travel and
        <= SWEPT_DEG of axis turn in the part frame (the table's turn included). Until 2026-11-17 this took at most
        60 samples, coarser than 1 mm on long motions."""
        ea = self._angle_now() if ea is None else float(ea)
        eb = ea if eb is None else float(eb)
        if bool(self.joint_moves_hit([qa], [qb], [ea], [eb])[0]):
            return True
        f = getattr(self.inner, "extra_swept", None)      # e.g. studio.stock_guard.StockGuard: the stone present
        return bool(f(qa, qb, ea, eb)) if f is not None else False

    def in_collision_swept(self, qa, qb, ea=None, eb=None) -> bool:
        ea_ = self._angle_now() if ea is None else float(ea)
        eb_ = ea_ if eb is None else float(eb)
        if bool(self.joint_moves_hit([qa], [qb], [ea_], [eb_])[0]):      # the cutter; the inner backend's own below
            return True
        return bool(self.inner.in_collision_swept(qa, qb, ea, eb))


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
            for d in dists:
                T = Tc.copy()
                T[:3, 3] = Tc[:3, 3] - Tc[:3, 2] * (d / 1000.0)
                for rung, value, cands in RP.end_levels(T, off_m, repair, ball):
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
                        return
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
    X, Ex, own = [], [], []
    for j in range(1, n):
        if kinds[j] in cut or not (oks[j] and oks[j - 1]):
            continue
        jump = max(float(np.max(np.abs(Q[j] - Q[j - 1]))), abs(float(E[j] - E[j - 1])))
        if jump <= lim + 1e-9:
            continue
        ts = np.linspace(0.0, 1.0, int(math.ceil(jump / lim)) + 1)[1:-1]
        X.append(Q[j - 1][None] + (Q[j] - Q[j - 1])[None] * ts[:, None])
        Ex.append(E[j - 1] + (E[j] - E[j - 1]) * ts)
        own.append(np.full(len(ts), j))
    if not X:
        return 0, held
    own = np.concatenate(own)
    hit = np.asarray(collides_many(backend, np.concatenate(X), np.concatenate(Ex)), bool)
    bad = sorted({int(j) for j in own[hit]})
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
                for f in EXIT_RETREATS:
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
                if qe is not None:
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
        if oks[k] and not jump:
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
            if qe is not None:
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
                if ql is not None:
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