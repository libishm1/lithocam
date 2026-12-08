# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Stage timers for a planning run (python/tools/bench_planner.py). Active only when LITHOCAM_STAGE_DIR is set and
this folder is first on PYTHONPATH, so the parent and every lithocam worker (which inherit both) load it at start.

It wraps a short list of functions as their modules are imported and accumulates, per (label, phase, mechanism): calls,
inclusive seconds and exclusive seconds (inclusive minus the wrapped callees). No per-call record is kept. Every
process writes stage_<pid>.json into LITHOCAM_STAGE_DIR every LITHOCAM_STAGE_PERIOD seconds (default 30) and at exit;
bench_planner.py merges them into one status file while the run goes.

Phases (where the time is spent): generate (the passes of a statue step), solve (the joint solution of its
moves, with ladder inside it), split (cuts the arm cannot follow), ladder, link_ends, link_moves, t1, t2, t3 (with t3.tree, t3.tree_swept,
t3.shortcut, t3.shortcut_swept, t3.verify), tc (clearance tier), after (the cutter guard on the motion the expansion
adds after planning), other.
Mechanisms (what spends it; exclusive seconds add up to the wrapped total):
  guard.query    CutterGuard._distances: the mesh query of the sphere chain (numpy or compiled) and its prefilter
  guard          the rest of the cutter guard under CutterGuard._hits_at (poses, chain, bound)
  guard.poses    CutterGuard._moves_hit outside _hits_at: sampling a motion (forward kinematics, part poses)
  cell.contact   the collision cell's discrete contact test
  cell.swept     the collision cell's continuous cast
  field          the distance-field proofs (discrete and swept)
  gpu.clear      the GPU clear pre-filter's batch (mirror poses, kernels; LITHOCAM_GPU_CLEAR=1); gpu.self the
                 Bullet check of a cleared sample's self pairs. Counters (group gpu_clear): cleared, to_bullet,
                 spot_checked, disagree, gpu_rows, gpu_ms, self_checks, refused, errors
  generate, solve, split, tier, tree, shortcut, verify, ladder, link_ends, link_moves: the planner's own Python
  (and whatever it calls that is not wrapped) around them
  W5 (2026-12-03, GPU_PLAN.md): the stages that were untimed: rough_chain (the roughing chain), occupancy, edt (part
  distance transform), mesh.closest, posture, posture.mask, ik.layer (batched ladder IK), ik.mask, ladder.dp (the
  least-cost run), ladder.edge (edge weights), collide.many and collide.one (the lazy loop around the Bullet test),
  stock.edt, stock.freecubes, stock.lower_bound, stock.excess, cutter.gap (the stone guard) and record.
  Decision counters (group decisions, lithocam.decisions) and their bounded log (decision_log): the tries, order,
  winner and time of every place the planner tries alternatives (bandit audit phase A).

With LITHOCAM_CAPTURE_DIR set the same finder also loads tools/bench_stages.py and lets it patch lithocam.robot and
lithocam.studio.planner (input capture for the GPU harness, and the ladder oracle study).

The wrapped set is small on purpose: about 1 microsecond per wrapped call, a few million calls per program. The
code paths are unchanged; only timers are added."""
import os

_DIR = os.environ.get("LITHOCAM_STAGE_DIR")
_CAP = os.environ.get("LITHOCAM_CAPTURE_DIR")
_TARGETS = {}              # module name -> patch functions, run in order after the module is executed
if _DIR:
    import atexit
    import importlib.abc
    import json
    import sys
    import time

    _PERIOD = float(os.environ.get("LITHOCAM_STAGE_PERIOD", "30") or 30)
    _STACK = []            # per frame: [t0, child seconds]
    _PHASE = ["other"]
    _ACC = {}              # (label, phase, mechanism) -> [calls, inclusive s, exclusive s]
    _LABEL = ["", 0.0]     # the run's present label (the program being planned) and when it was last read
    _LABEL_FILE = os.path.join(_DIR, "label.txt")
    _LABEL_PERIOD = 5.0

    def _label(now):
        """The label in LITHOCAM_STAGE_DIR/label.txt (bench_planner.py writes the program name there), read at
        most every _LABEL_PERIOD seconds: time is booked under the label read last."""
        _LABEL[1] = now
        try:
            with open(_LABEL_FILE) as f:
                _LABEL[0] = f.read().strip()[:60]
        except OSError:
            pass
    _T0 = time.time()
    _last = [time.perf_counter()]
    _pc = time.perf_counter

    def _dump(force=False):
        now = _pc()
        if not force and now - _last[0] < _PERIOD:
            return
        _last[0] = now
        out = {"pid": os.getpid(), "argv": [str(a) for a in sys.argv[:3]], "started": _T0, "written": time.time(),
               "phase_now": list(_PHASE),
               "acc": [[lb, p, n, c, round(i, 4), round(e, 4)] for (lb, p, n), (c, i, e) in list(_ACC.items())]}
        try:
            cf = sys.modules.get("lithocam.collfield")
            rb = sys.modules.get("lithocam.robot")
            so = sys.modules.get("lithocam.studio.statue_ops")
            out["collfield"] = dict(cf.COUNTS) if cf is not None else {}
            out["robot"] = dict(rb.COUNTS) if rb is not None and hasattr(rb, "COUNTS") else {}
            out["guard_query"] = dict(getattr(so, "GUARD_QUERY_COUNTS", {})) if so is not None else {}
            gcm = sys.modules.get("lithocam.gpu.clear")       # cleared, to_bullet, spot_checked, disagree, gpu_ms, ...
            out["gpu_clear"] = dict(gcm.COUNTS) if gcm is not None else {}
            dm = sys.modules.get("lithocam.decisions")        # bandit audit phase A: tries, order, winner, time
            if dm is not None:
                out["decisions"] = dict(dm.COUNTS)
                out["decision_log"] = list(dm.LOG)
        except Exception:  # noqa: BLE001 - counters are optional
            pass
        try:
            tmp = os.path.join(_DIR, "stage_{}.json.tmp".format(os.getpid()))
            with open(tmp, "w") as f:
                json.dump(out, f)
            os.replace(tmp, os.path.join(_DIR, "stage_{}.json".format(os.getpid())))
        except OSError:
            pass

    atexit.register(_dump, True)

    def _wrap(fn, name, phase=None):
        def w(*a, **k):
            ph = None
            if phase is not None:
                ph = phase(a, k) if callable(phase) else phase
                if ph is not None:
                    _PHASE.append(ph)
            fr = [_pc(), 0.0]
            _STACK.append(fr)
            try:
                return fn(*a, **k)
            finally:
                dt = _pc() - fr[0]
                _STACK.pop()
                if _STACK:
                    _STACK[-1][1] += dt
                now = fr[0] + dt
                if now - _LABEL[1] >= _LABEL_PERIOD:
                    _label(now)
                key = (_LABEL[0], _PHASE[-1], name)
                e = _ACC.get(key)
                if e is None:
                    e = _ACC[key] = [0, 0.0, 0.0]
                e[0] += 1
                e[1] += dt
                e[2] += dt - fr[1]
                if ph is not None:
                    _PHASE.pop()
                if now - _last[0] >= _PERIOD:
                    _dump()
        w.__wrapped__ = fn
        w.__name__ = getattr(fn, "__name__", name)
        return w

    def _setm(cls, nm, label, phase=None):
        raw = cls.__dict__.get(nm)
        if raw is None:
            return
        if isinstance(raw, staticmethod):
            setattr(cls, nm, staticmethod(_wrap(raw.__func__, label, phase)))
        elif isinstance(raw, classmethod):
            setattr(cls, nm, classmethod(_wrap(raw.__func__, label, phase)))
        else:
            setattr(cls, nm, _wrap(raw, label, phase))

    def _sub(suffix):
        def f(a, k):
            return _PHASE[-1].split(".")[0] + suffix
        return f

    def _rrt_phase(a, k):
        edge = a[9] if len(a) > 9 else k.get("edge")
        return "t3.tree_swept" if getattr(edge, "__name__", "") == "edge_sw" else "t3.tree"

    def _shortcut_phase(a, k):
        sw = k.get("swept", a[5] if len(a) > 5 else False)
        return _PHASE[-1].split(".")[0] + (".shortcut_swept" if sw else ".shortcut")

    def _after_phase(a, k):
        return "after" if _PHASE[-1] == "other" else None      # the guard called by the expansion itself

    def _patch_linkplan(m):
        m._tier1 = _wrap(m._tier1, "tier", "t1")
        m._tier2 = _wrap(m._tier2, "tier", "t2")
        m._tier3 = _wrap(m._tier3, "tier", "t3")
        m._tier_clearance = _wrap(m._tier_clearance, "tier", "tc")
        m._rrt_connect = _wrap(m._rrt_connect, "tree", _rrt_phase)
        m._shortcut = _wrap(m._shortcut, "shortcut", _shortcut_phase)
        _setm(m._Checker, "verify", "verify", _sub(".verify"))

    def _patch_statue_ops(m):
        G = m.CutterGuard
        _setm(G, "_moves_hit", "guard.poses", _after_phase)
        _setm(G, "_hits_at", "guard")
        _setm(G, "_distances", "guard.query")
        _setf(m, "_rough_chain", "rough_chain", "chain")
        m._finishing = _wrap(m._finishing, "generate", "generate")
        m.solve_e1_moves = _wrap(m.solve_e1_moves, "solve", "solve")
        m.split_unfollowed = _wrap(m.split_unfollowed, "split", "split")
        m.fix_link_ends = _wrap(m.fix_link_ends, "link_ends", "link_ends")
        m.check_link_moves = _wrap(m.check_link_moves, "link_moves", "link_moves")

    def _setf(m, nm, label, phase=None):
        f = getattr(m, nm, None)
        if f is not None:
            setattr(m, nm, _wrap(f, label, phase))

    def _patch_planner(m):
        if hasattr(m, "ladder"):
            m.ladder = _wrap(m.ladder, "ladder", "ladder")
        _setf(m, "_solve_layers", "ladder.dp")
        _setf(m, "_edge_w", "ladder.edge")
        _setf(m, "collides_many", "collide.many")
        _setf(m, "collides", "collide.one")
        T = getattr(m, "TesseractBackend", None)
        if T is not None:
            _setm(T, "ik_layer_fn", "ik.layer")
            _setm(T, "ik_branch_mask", "ik.mask")

    def _patch_statue(m):
        for nm, lb in (("occupancy", "occupancy"), ("_edt_pass", "edt")):
            _setf(m, nm, lb)
        if getattr(m, "MeshQuery", None) is not None:
            _setm(m.MeshQuery, "closest", "mesh.closest")

    def _patch_posture(m):
        _setf(m, "plan", "posture")
        if getattr(m, "_Solver", None) is not None:
            _setm(m._Solver, "mask", "posture.mask")

    def _patch_stock_guard(m):
        if getattr(m, "StockModel", None) is not None:
            _setm(m.StockModel, "_edt_g", "stock.edt")
            _setm(m.StockModel, "_lower_bound", "stock.lower_bound")
            _setm(m.StockModel, "excess_meets", "stock.excess")
        if getattr(m, "FreeCubes", None) is not None:
            _setm(m.FreeCubes, "build", "stock.freecubes")
        _setf(m, "cylinder_gap", "cutter.gap")
        _setf(m, "record_rough", "record")

    def _patch_robot(m):
        C = getattr(m, "Cell", None)
        if C is None:
            return
        _setm(C, "_contact", "cell.contact")
        _setm(C, "in_collision_swept", "cell.swept")

    def _patch_collfield(m):
        P = getattr(m, "PartFieldPrefilter", None)
        if P is None:
            return
        for nm in ("proven", "proven_clear", "proven_swept", "proven_many", "check_sequence"):
            _setm(P, nm, "field")

    def _patch_gpu_clear(m):
        G = getattr(m, "GpuClear", None)
        if G is not None:
            _setm(G, "verdicts", "gpu.clear")             # mirror poses, kernels, copies (LITHOCAM_GPU_CLEAR=1)
            _setm(G, "self_check", "gpu.self")            # Bullet on the self pairs of a cleared sample

    for _n, _f in (("lithocam.linkplan", _patch_linkplan), ("lithocam.studio.statue_ops", _patch_statue_ops),
                   ("lithocam.gpu.clear", _patch_gpu_clear),
                   ("lithocam.studio.planner", _patch_planner), ("lithocam.robot", _patch_robot),
                   ("lithocam.collfield", _patch_collfield), ("lithocam.statue", _patch_statue),
                   ("lithocam.studio.posture", _patch_posture), ("lithocam.studio.stock_guard", _patch_stock_guard)):
        _TARGETS.setdefault(_n, []).append(_f)

if _CAP:
    import sys as _sys

    def _cap_patch(which):
        def f(module):
            here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            if here not in _sys.path:
                _sys.path.append(here)
            import bench_stages
            getattr(bench_stages, which)(module)
        return f
    _TARGETS.setdefault("lithocam.robot", []).append(_cap_patch("patch_robot"))
    _TARGETS.setdefault("lithocam.studio.planner", []).append(_cap_patch("patch_planner"))

if _DIR or _CAP:
    import importlib.abc
    import sys

    class _Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name not in _TARGETS:
                return None
            for f in sys.meta_path:
                if f is self or not hasattr(f, "find_spec"):
                    continue
                spec = f.find_spec(name, path, target)
                if spec is not None:
                    break
            else:
                return None
            ld = spec.loader
            orig = ld.exec_module

            def exec_module(module, _orig=orig, _name=name):
                _orig(module)
                for fn in _TARGETS[_name]:
                    try:
                        fn(module)
                    except Exception as e:  # noqa: BLE001 - a timer that cannot patch must not stop the run
                        sys.stderr.write("stage_poll: {} not patched: {!r}\n".format(_name, e))
            ld.exec_module = exec_module
            return spec

    sys.meta_path.insert(0, _Finder())
