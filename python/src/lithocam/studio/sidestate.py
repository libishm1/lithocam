# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Side state of a generator or planner call: what it writes outside its return value (SP3, worker processes).

Some step code keeps module-level dicts: REPORTS (statue_ops, draw_ops, stone_ops, stoneplan_ops: the numbers of
the last call per step, read by the studio and the tests) and statue_ops._LAST_STEP (the REPORTS key of the step
generated last; solve_e1_cl, a planning call, adds to that entry). When a worker process runs the call, those
writes happen in the worker. They are carried to the parent exactly, or not at all:

- In the worker the call runs under `capture()`: the tracked dicts are replaced by recording dicts that log every
  read of a key the call did not write itself (with the value seen, as pickle bytes) and every write (set,
  setdefault, delete). Any other use of a container whose content the call did not write (iteration, len, copy,
  comparison) logs a read of the whole container. At the end the log is replayed onto a copy of the start state and
  compared with the end state (pickle bytes); a difference (a write the recorder did not see) makes the capture
  inexact.
- The parent, at the point in program order where the serial path makes the call, runs `apply(log)`: every logged
  read must see the same value in the parent's own dicts (else nothing is applied and the parent computes the step
  itself), then the writes are applied in order. The parent's dicts are then what the serial call leaves.

A worker resets the tracked dicts to their import-time content at the start of each job (`reset()`).
LITHOCAM_SIDESTATE is not a switch: without this, worker results whose call wrote side state would be wrong."""
from __future__ import annotations

import copy
import importlib
import pickle
from contextlib import contextmanager
from typing import Dict, List, Optional, Tuple

TRACKED: Tuple[Tuple[str, str], ...] = (("statue_ops", "REPORTS"), ("statue_ops", "_LAST_STEP"),
                                        ("draw_ops", "REPORTS"), ("stone_ops", "REPORTS"),
                                        ("stoneplan_ops", "REPORTS"))
_MISSING = object()
_INITIAL: Dict[Tuple[str, str], bytes] = {}


def _dicts() -> Dict[Tuple[str, str], dict]:
    """The tracked dicts that exist in this process (a module that does not import is left out)."""
    out = {}
    for mod, name in TRACKED:
        try:
            m = importlib.import_module("lithocam.studio." + mod)
        except Exception:   # noqa: BLE001 - an optional pack: nothing to track
            continue
        d = getattr(m, name, None)
        if isinstance(d, dict):
            out[(mod, name)] = d
    return out


def _canon(v):
    """A value as nested tuples of type names and exact texts: equal exactly when the values are equal with the
    same types and key order (pickle bytes are not: they also encode which objects are shared)."""
    if isinstance(v, dict):
        return ("dict", tuple((_canon(k), _canon(x)) for k, x in dict.items(v)))
    if isinstance(v, (list, tuple)):
        return (type(v).__name__, tuple(_canon(x) for x in v))
    try:
        import numpy as np
        if isinstance(v, np.ndarray):
            return ("ndarray", v.dtype.str, v.shape, v.tobytes().hex())
    except ImportError:
        pass
    return (type(v).__name__, repr(v))                 # float repr round-trips exactly


def _b(v) -> bytes:
    return repr(_canon(v)).encode("utf-8")


def _plain(v):
    """A deep copy with recording dicts turned back into plain dicts."""
    if isinstance(v, dict):
        return {k: _plain(x) for k, x in dict.items(v)}
    if isinstance(v, list):
        return [_plain(x) for x in v]
    if isinstance(v, tuple):
        return tuple(_plain(x) for x in v)
    return copy.deepcopy(v)


class Inexact(Exception):
    pass


class _Rec(dict):
    """A dict that logs reads of keys it did not write in this call and every write, with its path."""

    def __init__(self, data, log: list, path: tuple, written_all: bool):
        super().__init__(data)
        self._log, self._path = log, path
        self._w = set(dict.keys(self)) if written_all else set()     # keys whose value this call set
        self._fresh = written_all                                    # whole content written in this call

    # ------------------------------------------------------------------ helpers
    def _child(self, k, v):
        """A dict value as a recording child (so writes into it are logged too)."""
        if isinstance(v, dict) and not isinstance(v, _Rec):
            v = _Rec(v, self._log, self._path + (k,), k in self._w)
            dict.__setitem__(self, k, v)
        return v

    def _read(self, k):
        if k in self._w:
            return
        v = dict.get(self, k, _MISSING)
        if v is _MISSING:
            self._log.append(("read", self._path + (k,), False, b""))
        elif isinstance(v, dict):
            self._log.append(("isdict", self._path + (k,)))           # its keys are read (and logged) one by one
        else:
            self._log.append(("read", self._path + (k,), True, _b(_plain(v))))

    def _whole(self):
        if not self._fresh:
            self._log.append(("read", self._path, True, _b(_plain(self))))
            self._fresh = True                                       # logged once; later reads see that value
            self._w |= set(dict.keys(self))

    # ------------------------------------------------------------------ reads
    def __getitem__(self, k):
        self._read(k)
        return self._child(k, dict.__getitem__(self, k))

    def get(self, k, default=None):
        self._read(k)
        if dict.__contains__(self, k):
            return self._child(k, dict.__getitem__(self, k))
        return default

    def __contains__(self, k):
        self._read(k)
        return dict.__contains__(self, k)

    def __iter__(self):
        self._whole()
        return dict.__iter__(self)

    def keys(self):
        self._whole()
        return dict.keys(self)

    def values(self):
        self._whole()
        return [self._child(k, dict.__getitem__(self, k)) for k in list(dict.keys(self))]

    def items(self):
        self._whole()
        return [(k, self._child(k, dict.__getitem__(self, k))) for k in list(dict.keys(self))]

    def __len__(self):
        self._whole()
        return dict.__len__(self)

    def __eq__(self, other):
        self._whole()
        return dict.__eq__(self, other)

    __hash__ = None

    def copy(self):
        self._whole()
        return _plain(self)

    def __reduce_ex__(self, protocol):
        self._whole()
        return (dict, (_plain(self),))

    # ------------------------------------------------------------------ writes
    def __setitem__(self, k, v):
        self._log.append(("set", self._path + (k,), _plain(v)))
        self._w.add(k)
        dict.__setitem__(self, k, v)
        self._child(k, v)

    def setdefault(self, k, default=None):
        if dict.__contains__(self, k):
            return self.__getitem__(k)                   # a read of the value there (or of "a dict is there")
        if k not in self._w and isinstance(default, dict) and not default:
            # absent: an empty container is made. In the parent the same call keeps an existing dict, so this is
            # logged as "setdefault", not as a read of absence; the container's keys are logged one by one when
            # read (its content in the parent may be larger than here)
            self._log.append(("setdefault", self._path + (k,)))
            child = _Rec({}, self._log, self._path + (k,), False)
            dict.__setitem__(self, k, child)
            self._w.add(k)
            return child
        self._read(k)
        self.__setitem__(k, default)
        return self.__getitem__(k)

    def __delitem__(self, k):
        self._log.append(("del", self._path + (k,)))
        self._w.add(k)
        dict.__delitem__(self, k)

    def pop(self, k, *default):
        self._read(k)
        if dict.__contains__(self, k):
            v = dict.__getitem__(self, k)
            self.__delitem__(k)
            return v
        if default:
            return default[0]
        raise KeyError(k)

    def update(self, *a, **kw):
        for k, v in dict(*a, **kw).items():
            self[k] = v

    def clear(self):
        for k in list(dict.keys(self)):
            self.__delitem__(k)

    def popitem(self):
        raise Inexact("popitem on a tracked dict")


def _nav(roots: dict, path: tuple, create: bool = False):
    """(container, key) of `path` in the plain roots; container None when a parent is missing."""
    d = roots.get(path[0])
    for k in path[1:-1]:
        if not isinstance(d, dict):
            return None, path[-1]
        nxt = d.get(k, _MISSING)
        if nxt is _MISSING:
            if not create:
                return None, path[-1]
            nxt = d[k] = {}
        d = nxt
    return (d if isinstance(d, dict) else None), path[-1]


def _replay(roots: dict, log: List[tuple], check: bool) -> bool:
    """Apply the log to `roots` ({(module, name): dict}); with check, only test the reads (nothing changes).
    Returns False when a read differs (check) or a write has no container."""
    for op in log:
        kind, path = op[0], op[1]
        if kind in ("read", "isdict"):
            if not check:
                continue
            if len(path) == 1:
                cur = roots.get(path[0], _MISSING)
            else:
                d, k = _nav(roots, path)
                cur = _MISSING if d is None else d.get(k, _MISSING)
            if kind == "isdict":
                if not isinstance(cur, dict):
                    return False
            elif op[2] != (cur is not _MISSING) or (op[2] and _b(_plain(cur)) != op[3]):
                return False
            continue
        if check:
            continue
        d, k = _nav(roots, path, create=False)
        if d is None:
            return False
        if kind == "set":
            d[k] = _plain(op[2])
        elif kind == "setdefault":
            if not isinstance(d.setdefault(k, {}), dict):
                return False
        elif kind == "del":
            d.pop(k, None)
    return True


@contextmanager
def capture(out: dict):
    """Run the body with the tracked dicts recording; out["log"] = the log, or out["inexact"] = the reason."""
    roots = _dicts()
    log: List[tuple] = []
    start = {key: _plain(d) for key, d in roots.items()}
    mods = {}
    for (mod, name), d in roots.items():
        m = importlib.import_module("lithocam.studio." + mod)
        mods[(mod, name)] = (m, d)
        setattr(m, name, _Rec(d, log, ((mod, name),), False))
    try:
        yield out
    finally:
        end = {}
        for key, (m, d) in mods.items():
            rec = getattr(m, key[1])
            end[key] = _plain(rec) if isinstance(rec, dict) else rec
            d.clear()
            if isinstance(end[key], dict):
                d.update(end[key])
            setattr(m, key[1], d)                    # the module's own dict object again, with the end content
        try:
            sim = copy.deepcopy(start)
            if not _replay(sim, log, False) or _b(sim) != _b(end):
                out["inexact"] = "the side-state log does not reproduce the end state"
            else:
                out["log"] = log
        except Inexact as e:
            out["inexact"] = str(e)
        except Exception as e:   # noqa: BLE001 - an unpicklable value: not carried
            out["inexact"] = "side state not carried: {}".format(e)


def apply(side: Optional[dict]) -> bool:
    """Apply a worker's side-state log here. True when applied (or nothing to apply); False when a logged read
    differs from this process's state or the capture was inexact: nothing was changed, compute the step here."""
    if not side:
        return True
    if side.get("inexact"):
        return False
    log = side.get("log") or []
    if not log:
        return True
    roots = _dicts()
    if not _replay(roots, log, True):
        return False
    trial = {k: _plain(d) for k, d in roots.items()}
    if not _replay(trial, log, False):               # a dry run: every write finds its container
        return False
    return _replay(roots, log, False)                # in place: other modules may hold the dict objects


def reset() -> None:
    """The tracked dicts back to their content when this was first called (a worker, at the start of a job)."""
    roots = _dicts()
    if not _INITIAL:
        for key, d in roots.items():
            _INITIAL[key] = pickle.dumps(_plain(d), protocol=5)
    for key, d in roots.items():
        d.clear()
        if key in _INITIAL:
            d.update(pickle.loads(_INITIAL[key]))


WALL_CLOCK_KEYS = ("plan_s", "solve_s")   # report fields that hold measured seconds (differ between any two runs)


def _drop_clock(v):
    if isinstance(v, dict):
        return {k: _drop_clock(x) for k, x in v.items() if k not in WALL_CLOCK_KEYS}
    return v


def state() -> Dict[str, dict]:
    """A plain copy of the tracked dicts, {"module.NAME": dict} (tests save and restore with it)."""
    return {"{}.{}".format(*k): _plain(v) for k, v in sorted(_dicts().items())}


def snapshot(wall_clock: bool = True) -> bytes:
    """The tracked dicts as bytes (tests: serial and parallel runs leave the same side state). wall_clock=False
    leaves out the fields that hold measured seconds (WALL_CLOCK_KEYS): they differ between two serial runs too."""
    d = {"{}.{}".format(*k): _plain(v) for k, v in sorted(_dicts().items())}
    return _b(d if wall_clock else _drop_clock(d))


__all__ = ["capture", "apply", "reset", "snapshot", "TRACKED", "Inexact"]
