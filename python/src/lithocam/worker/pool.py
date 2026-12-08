# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""A pool of lithocam worker processes (`python -m lithocam.worker`), supervised from the calling process.

- Jobs wait in a priority queue here (lower first, then submission order); a worker runs one job at a time.
- A worker loads a station (load_station) before its first job for that station and keeps it: later jobs and
  later Generates with the same station key load nothing.
- Crash: when a worker's stream ends (or a frame is broken) the worker is dead; its job is retried once on another
  worker; a second crash fails the job with WorkerCrashed (an error issue for the expansion, never a crash of the
  caller).
- Cancel(tag): queued jobs of the tag are dropped; workers running one are killed (a native call cannot be
  interrupted any other way) and replaced when work comes.
- Size: at most `size` workers and never more than MAX_WORKERS; a new worker starts only while the available
  physical memory stays above the reserve plus one worker's footprint (measured on the loaded workers).
- Workers exit when their stdin closes, so they never outlive the caller; atexit shuts the pool down.
"""
from __future__ import annotations

import atexit
import collections
import concurrent.futures as cf
import itertools
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional

from . import protocol as P
from . import sysmem

MAX_WORKERS = 8                 # D15: never more worker processes than this
DEFAULT_RESERVE_MB = 4096       # physical memory kept free for the studio, the OS and other work
EST_MB = 600.0                  # footprint of a worker before one was measured (no Tesseract cell)
EST_CELL_MB = 1200.0            # ... with a Tesseract cell and its distance field


class WorkerError(Exception):
    """A job failed inside the worker; `issues` as the worker sent them."""

    def __init__(self, issues):
        self.issues = issues or []
        super().__init__("; ".join(str(i.get("message", "")) for i in self.issues) or "worker error")


class WorkerCoreMissing(WorkerError):
    """The worker started but cannot run jobs because the compiled core (_lithocam) is missing (issue code
    "no_core"). Not a crash: the worker stays up and answers every job with this. Any other import failure of the
    job module is a plain WorkerError (issue code "import")."""


def job_error(issues) -> WorkerError:
    """The exception for a job's error issues: WorkerCoreMissing for the missing core, else WorkerError."""
    if any(i.get("code") == "no_core" for i in issues or []):
        return WorkerCoreMissing(issues)
    return WorkerError(issues)


class WorkerCrashed(Exception):
    """The worker died twice while running the job. An error issue: posting stays refused."""
    lithocam_error = True


class JobCancelled(Exception):
    pass


def default_workers() -> int:
    """The default worker count (owner's ruling: 8 when that is faster, fewer when the machine suits fewer):
    min(8, physical cores // 2, workers the free memory holds), at least 1. Half the physical cores: the parent's
    own planning is the critical path of a Generate and slows when workers take every core (speed3b REPORT: 4 was
    faster than 2 under load; 8 not yet measured on an idle machine). Memory: (available physical memory - the 4 GB
    reserve) / the footprint of a worker with a Tesseract cell (EST_CELL_MB). Physical cores from
    sysmem.physical_cores(), the logical count when unknown. The memory cap still applies when each worker starts.
    LITHOCAM_WORKERS=n overrides; LITHOCAM_WORKER_DEFAULT=sp3 restores min(8, logical cores - 2)."""
    logical = os.cpu_count() or 2
    if os.environ.get("LITHOCAM_WORKER_DEFAULT", "").strip().lower() == "sp3":
        return max(1, min(MAX_WORKERS, logical - 2))
    cores = sysmem.physical_cores() or logical
    mem = int((sysmem.available_mb() - DEFAULT_RESERVE_MB) // EST_CELL_MB)
    return max(1, min(MAX_WORKERS, cores // 2, mem))


def default_rule() -> dict:
    """The inputs of default_workers() (for reports and the pool info)."""
    return {"physical_cores": sysmem.physical_cores(), "logical_cores": os.cpu_count(),
            "available_mb": round(sysmem.available_mb()), "reserve_mb": DEFAULT_RESERVE_MB,
            "worker_mb": EST_CELL_MB, "rule": os.environ.get("LITHOCAM_WORKER_DEFAULT", "") or "sp3b",
            "default": default_workers()}


def worker_priority() -> str:
    """Process priority of new workers: "below" (below normal: the studio process, whose own planning is the
    critical path of a Generate, keeps its cores; SP3c) or "normal" (the SP3 behaviour), from
    LITHOCAM_WORKER_PRIORITY (default "below"). Timing only: results do not depend on it."""
    v = os.environ.get("LITHOCAM_WORKER_PRIORITY", "below").strip().lower()
    return "normal" if v in ("normal", "0", "off", "no", "false") else "below"


_ENV_OWN = ("LITHOCAM_WORKERS", "LITHOCAM_THREADS")     # set by the pool in each worker


def env_fingerprint() -> tuple:
    """The LITHOCAM_* environment a worker inherits when it starts (without the keys the pool sets itself). A
    switch changed later in this process would not reach running workers, so get_pool() restarts the pool when
    this changes."""
    return tuple(sorted((k, v) for k, v in os.environ.items() if k.startswith("LITHOCAM_") and k not in _ENV_OWN))


def workers_setting() -> int:
    """LITHOCAM_WORKERS (1 = everything in the calling process), else default_workers()."""
    v = os.environ.get("LITHOCAM_WORKERS", "").strip()
    if v:
        try:
            return max(1, min(MAX_WORKERS, int(v)))
        except ValueError:
            pass
    return default_workers()


class _Job:
    __slots__ = ("id", "kind", "header", "blob", "key", "cell", "tag", "prio", "seq", "future", "tries", "worker",
                 "state", "progress", "t_submit", "t_start", "needs_cell_ready", "on_event")

    def __init__(self, jid, kind, header, blob, key, cell, tag, prio, seq, progress, needs_cell_ready,
                 on_event=None):
        self.on_event = on_event
        self.id, self.kind, self.header, self.blob = jid, kind, header, blob
        self.key, self.cell, self.tag, self.prio, self.seq = key, cell, tag, prio, seq
        self.future: cf.Future = cf.Future()
        self.tries = 0
        self.worker = None
        self.state = "queued"
        self.progress = progress
        self.t_submit = time.perf_counter()
        self.t_start = None
        self.needs_cell_ready = needs_cell_ready


class _Worker:
    def __init__(self, n: int):
        self.n = n
        self.proc: Optional[subprocess.Popen] = None
        self.pid = None               # the interpreter's own pid (from hello; a venv launcher may sit between)
        self.state = "starting"       # starting, ready, dead
        self.job: Optional[_Job] = None
        self.key = None               # station loaded (or being loaded)
        self.cell = False             # Tesseract cell loaded for self.key
        self.cell_pending = False
        self.wlock = threading.Lock()
        self.threads = None           # LITHOCAM_THREADS the worker runs with now
        self.err = collections.deque(maxlen=200)
        self.t_spawn = time.perf_counter()
        self.hello_s = None
        self.load_info = {}
        self.jobs_done = 0
        self.exitcode = None


class Pool:
    def __init__(self, size: Optional[int] = None, threads: Optional[int] = None,
                 reserve_mb: Optional[float] = None):
        self.size = max(1, min(MAX_WORKERS, int(size or workers_setting())))
        cores = os.cpu_count() or 2
        env_t = os.environ.get("LITHOCAM_WORKER_THREADS", "").strip()
        self.threads = int(threads or (int(env_t) if env_t.isdigit() else max(1, (cores - 2) // self.size)))
        # cores shared by the busy workers' native kernels; re-balanced as jobs start and end (a fixed count when
        # given: threads= or LITHOCAM_WORKER_THREADS). Results do not depend on it (core.threads: fixed blocks).
        self.thread_budget = None if (threads or env_t.isdigit()) else max(1, cores - 2)
        self.reserve_mb = float(reserve_mb if reserve_mb is not None else
                                os.environ.get("LITHOCAM_WORKER_RESERVE_MB", DEFAULT_RESERVE_MB))
        self._lock = threading.RLock()
        self._queue: List[_Job] = []
        self._workers: List[_Worker] = []
        self._ids = itertools.count(1)
        self._seq = itertools.count()
        self._wn = itertools.count(1)
        self._stations: Dict[str, bytes] = {}
        self._measured_mb = {False: None, True: None}
        self.stats = collections.Counter()
        self.events: List[dict] = []          # starts, crashes, kills, memory refusals (for the report and tests)
        self._closed = False
        self.incompatible = ""                # set when a worker speaks another protocol version
        self.env = env_fingerprint()          # what the workers of this pool inherit

    # ------------------------------------------------------------------ public
    def register_station(self, key: str, blob: bytes) -> None:
        """The load_station attachment of a station key (kept for workers that start later)."""
        with self._lock:
            self._stations[key] = blob

    def submit(self, kind: str, header: Optional[dict] = None, blob: Optional[bytes] = None, key: Optional[str] = None,
               cell: bool = False, tag=None, prio: float = 0.0, progress=None,
               needs_cell_ready: bool = False, on_event=None) -> cf.Future:
        """Queue a job; the future gives (reply header, reply attachment bytes or None) or raises WorkerError,
        WorkerCrashed or JobCancelled. `key`: the station the job needs loaded (`cell`: with its Tesseract cell).
        `needs_cell_ready`: run only on a worker whose cell is already loaded (collision chunks). `on_event`:
        called with every progress frame's header (plan_spec sends its anchor that way), in a reader thread."""
        with self._lock:
            if self._closed:
                raise RuntimeError("pool is shut down")
            j = _Job(next(self._ids), kind, dict(header or {}), blob, key, cell, tag, prio, next(self._seq), progress,
                     needs_cell_ready, on_event)
            self._queue.append(j)
            self._queue.sort(key=lambda x: (x.prio, x.seq))
            self.stats["submitted"] += 1
        self._pump()
        return j.future

    def cell_ready_idle(self, key: str) -> int:
        """Workers idle now with this station's cell loaded."""
        with self._lock:
            return sum(1 for w in self._workers if w.state == "ready" and w.job is None and w.key == key and w.cell)

    def cancel(self, tag, kill: bool = True) -> int:
        """Drop the queued jobs of `tag`; with kill, also kill the workers running one. Returns the jobs hit."""
        hit, victims = 0, []
        with self._lock:
            keep = []
            for j in self._queue:
                if j.tag == tag:
                    j.state = "cancelled"
                    j.future.set_exception(JobCancelled("cancelled"))
                    hit += 1
                else:
                    keep.append(j)
            self._queue = keep
            if kill:
                for w in self._workers:
                    if w.job is not None and w.job.tag == tag and w.state != "dead":
                        w.job.state = "cancelled"
                        if not w.job.future.done():
                            w.job.future.set_exception(JobCancelled("cancelled"))
                        hit += 1
                        victims.append(w)
        for w in victims:
            self._kill(w, "cancel")
        return hit

    def cancel_job(self, fut: cf.Future) -> str:
        """Stop one job without killing its worker: dropped when queued; when running, the worker is asked to stop
        at the job's next check (it keeps its station and cell). Returns "queued", "running" or ""."""
        send = None
        with self._lock:
            for j in self._queue:
                if j.future is fut:
                    self._queue.remove(j)
                    j.state = "cancelled"
                    if not fut.done():
                        fut.set_exception(JobCancelled("cancelled"))
                    return "queued"
            for w in self._workers:
                if w.job is not None and w.job.future is fut and w.state == "ready":
                    send = (w, w.job.id)
                    break
        if send is None:
            return ""
        w, jid = send
        try:
            with w.wlock:
                P.write_frame(w.proc.stdin, {"type": "cancel", "id": 0, "job": jid})
        except (OSError, ValueError):
            pass
        return "running"

    def kill_worker(self, w: _Worker, why: str = "test") -> None:
        """Kill one worker process now (tests and cancel)."""
        self._kill(w, why)

    def workers(self) -> List[_Worker]:
        with self._lock:
            return list(self._workers)

    def alive_pids(self) -> List[int]:
        """Interpreter pids of the workers that are still running (cancel and orphan tests)."""
        out = []
        for w in self.workers():
            for pid in (w.pid, w.proc.pid if w.proc else None):
                if pid and sysmem.alive(pid):
                    out.append(pid)
        return out

    def memory(self) -> dict:
        """Per worker: pid, state, station, cell, working set and private MB."""
        out = []
        for w in self.workers():
            if w.pid and w.state != "dead":
                out.append(dict(n=w.n, pid=w.pid, state=w.state, cell=w.cell, jobs=w.jobs_done,
                                hello_s=w.hello_s, **sysmem.process_mb(w.pid)))
        return {"workers": out, "available_mb": sysmem.available_mb(), "reserve_mb": self.reserve_mb,
                "est_mb": self._est(False), "est_cell_mb": self._est(True)}

    def shutdown(self, timeout: float = 3.0) -> None:
        with self._lock:
            self._closed = True
            for j in self._queue:
                if not j.future.done():
                    j.future.set_exception(JobCancelled("pool shut down"))
            self._queue = []
            ws = list(self._workers)
        for w in ws:
            if w.state != "dead" and w.proc is not None:
                try:
                    with w.wlock:
                        P.write_frame(w.proc.stdin, {"type": "shutdown", "id": 0})
                except (OSError, ValueError):
                    pass
        t_end = time.time() + timeout
        for w in ws:
            if w.proc is not None:
                try:
                    w.proc.wait(max(0.05, t_end - time.time()))
                except subprocess.TimeoutExpired:
                    self._kill(w, "shutdown")

    # ------------------------------------------------------------------ internals
    def _est(self, cell: bool) -> float:
        m = self._measured_mb[cell]
        return float(m) if m else (EST_CELL_MB if cell else EST_MB)

    def _alive(self) -> List[_Worker]:
        return [w for w in self._workers if w.state != "dead"]

    def capacity(self, cell: bool = False) -> int:
        """Workers the memory allows: (available + what the live workers use now - reserve) / one worker's
        footprint (measured peak working set of a loaded worker, else the estimate), capped by size and
        MAX_WORKERS."""
        alive = self._alive()
        used = sum(sysmem.process_mb(w.pid).get("rss_mb", 0.0) for w in alive if w.pid)
        budget = sysmem.available_mb() + used - self.reserve_mb
        return max(0, min(self.size, MAX_WORKERS, int(budget // self._est(cell))))

    def _can_start(self, cell: bool) -> bool:
        if self.incompatible:
            return False
        n = len(self._alive())
        if n >= min(self.size, MAX_WORKERS):
            return False
        cap = self.capacity(cell)
        if n >= cap:
            self.stats["memory_refusals"] += 1
            if not self.events or self.events[-1].get("event") != "memory_cap":
                self.events.append({"event": "memory_cap", "available_mb": sysmem.available_mb(),
                                    "est_mb": self._est(cell), "reserve_mb": self.reserve_mb, "alive": n,
                                    "capacity": cap})
            return False
        return True

    def _spawn(self) -> _Worker:
        w = _Worker(next(self._wn))
        env = dict(os.environ)
        env["LITHOCAM_THREADS"] = str(self.threads)
        env["LITHOCAM_WORKERS"] = "1"                     # a worker never starts workers of its own
        env["PYTHONUNBUFFERED"] = "1"
        src = str(Path(__file__).resolve().parents[2])    # python/src
        env["PYTHONPATH"] = src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        try:
            from ..studio.core import lc
            env.setdefault("LITHOCAM_CORE", str(Path(lc.__file__).resolve().parent))
        except Exception:   # noqa: BLE001 - the worker finds the core itself
            pass
        from ..gpu import service as gpu_service
        if gpu_service.enabled():                         # one GPU service for every worker (LITHOCAM_GPU_SERVICE=1)
            gpu_service.export_env(env)
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        low = worker_priority() == "below"
        pre = None
        if low and os.name == "nt":
            flags |= getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0x4000)   # a venv launcher's child inherits it
        elif low and hasattr(os, "nice"):
            pre = lambda: os.nice(5)  # noqa: E731
        w.proc = subprocess.Popen([sys.executable, "-m", "lithocam.worker"], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env, cwd=src,
                                  creationflags=flags, bufsize=0, preexec_fn=pre)
        self._workers.append(w)
        self.stats["started"] += 1
        self.events.append({"event": "start", "worker": w.n, "t": time.time()})
        threading.Thread(target=self._read, args=(w,), name="lithocam-pool-read-{}".format(w.n), daemon=True).start()
        threading.Thread(target=self._drain, args=(w,), name="lithocam-pool-err-{}".format(w.n), daemon=True).start()
        return w

    def _drain(self, w: _Worker) -> None:
        try:
            for ln in iter(w.proc.stderr.readline, b""):
                w.err.append(ln.decode("utf-8", "replace").rstrip())
        except (OSError, ValueError):
            pass

    def _read(self, w: _Worker) -> None:
        stream = w.proc.stdout
        try:
            h, _ = P.read_frame(stream)
            try:
                P.check_hello(h)
            except P.ProtocolError as e:              # another protocol version: no worker of this build is usable
                self._incompatible(w, str(e))
                return
            w.pid = int(h.get("pid") or w.proc.pid)
            w.hello_s = time.perf_counter() - w.t_spawn
            with self._lock:
                if w.state == "starting":
                    w.state = "ready"
            self._pump()
            while True:
                h, blob = P.read_frame(stream)
                self._on_frame(w, h, blob)
        except P.ProtocolError as e:
            w.err.append("protocol: {}".format(e))
            self.events.append({"event": "protocol_error", "worker": w.n, "message": str(e)})
            self._kill(w, "protocol")
            self._on_dead(w, protocol_error=str(e))
        except (EOFError, OSError, ValueError):
            self._on_dead(w)

    def _incompatible(self, w: _Worker, message: str) -> None:
        """A worker answered hello with another protocol version: the pool stops starting workers and fails every
        job with a "version" issue (the expansion then runs serially)."""
        self.events.append({"event": "version_mismatch", "worker": w.n, "message": message})
        self._kill(w, "version")
        with self._lock:
            self.incompatible = message
            w.state = "dead"
            failed, self._queue = self._queue, []
        for j in failed:
            if not j.future.done():
                j.future.set_exception(WorkerError([{"code": "version", "message": message}]))

    def _on_frame(self, w: _Worker, h: dict, blob) -> None:
        t = h.get("type")
        if t == "progress":
            j = w.job
            if j is not None and h.get("id") == j.id:
                for f, args in ((j.progress, (h.get("step"), h.get("text", ""))), (j.on_event, (h,))):
                    if f is not None:
                        try:
                            f(*args)
                        except Exception:   # noqa: BLE001 - a progress sink never breaks the pool
                            pass
            return
        if h.get("id") == "load":                         # the reply of a load_station the pool sent itself
            with self._lock:
                w.load_info = h
                if t == "result" and not h.get("mismatch"):
                    w.cell = bool(h.get("cell"))
                    mb = h.get("peak_mb") or h.get("rss_mb")
                    if mb:
                        c = bool(h.get("cell"))
                        prev = self._measured_mb[c]
                        self._measured_mb[c] = max(prev or 0.0, float(mb))
                else:
                    w.key, w.cell = None, False
                w.cell_pending = False
            return
        with self._lock:
            j = w.job
            if j is None or h.get("id") != j.id:
                return                                    # a late reply of a cancelled job
            w.job = None
            w.jobs_done += 1
            if j.kind == "load_station":                  # a warm-up job (pool.warm)
                if t == "result" and not h.get("mismatch"):
                    w.cell = w.cell or bool(h.get("cell"))
                    mb = h.get("peak_mb") or h.get("rss_mb")
                    if mb:
                        c = bool(h.get("cell"))
                        self._measured_mb[c] = max(self._measured_mb[c] or 0.0, float(mb))
            j.state = "done"
            self.stats["done"] += 1
        if not j.future.done():
            if t == "error":
                issues = h.get("issues") or []
                if any(i.get("code") == "cancelled" for i in issues):
                    j.future.set_exception(JobCancelled("cancelled"))
                else:
                    j.future.set_exception(job_error(issues))
            else:
                j.future.set_result((h, blob))
        self._pump()

    def _on_dead(self, w: _Worker, protocol_error: str = "") -> None:
        if w.proc is not None:
            try:
                w.exitcode = w.proc.wait(5)
            except subprocess.TimeoutExpired:
                w.exitcode = None
        with self._lock:
            if w.state == "dead":
                return
            w.state = "dead"
            j, w.job = w.job, None
            self.stats["deaths"] += 1
            self.events.append({"event": "dead", "worker": w.n, "exitcode": w.exitcode, "t": time.time(),
                                "job": j.kind if j else None, "stderr": list(w.err)[-5:]})
            if j is not None and j.state not in ("cancelled", "done"):
                j.tries += 1
                if j.tries <= 1:                          # retried once on another worker
                    j.state, j.worker = "queued", None
                    self._queue.append(j)
                    self._queue.sort(key=lambda x: (x.prio, x.seq))
                    self.stats["retries"] += 1
                else:
                    j.state = "done"
                    if not j.future.done():
                        j.future.set_exception(WorkerCrashed(
                            "the worker process crashed twice on this job (last exit code {}){}".format(
                                w.exitcode, "; " + protocol_error if protocol_error else "")))
        self._pump()

    def _kill(self, w: _Worker, why: str) -> None:
        self.events.append({"event": "kill", "worker": w.n, "why": why, "t": time.time()})
        self.stats["kills"] += 1
        for pid in (w.pid,):
            if pid:
                try:
                    os.kill(pid, signal.SIGTERM)          # Windows: TerminateProcess
                except OSError:
                    pass
        if w.proc is not None:
            try:
                w.proc.kill()
            except OSError:
                pass

    def _pump(self) -> None:
        """Give queued jobs to idle ready workers; start workers while jobs wait and the caps allow."""
        sends = []
        with self._lock:
            if self._closed:
                return
            for w in self._workers:
                if w.state != "ready" or w.job is not None:
                    continue
                pick = None
                for j in self._queue:
                    if j.needs_cell_ready and not (w.key == j.key and w.cell):
                        continue
                    pick = j
                    break
                if pick is None:
                    continue
                self._queue.remove(pick)
                pick.state, pick.worker, pick.t_start = "running", w, time.perf_counter()
                w.job = pick
                frames = []
                if pick.key is not None and (w.key != pick.key or (pick.cell and not w.cell)) and \
                        pick.kind != "load_station":
                    blob = self._stations.get(pick.key)
                    if blob is not None:
                        frames.append(({"type": "load_station", "id": "load", "key": pick.key, "cell": bool(pick.cell)},
                                       blob))
                        w.key = pick.key
                        w.cell_pending = bool(pick.cell)
                if pick.kind == "load_station":
                    w.key = pick.key
                frames.append((dict(pick.header, type=pick.kind, id=pick.id, key=pick.key), pick.blob))
                sends.append((w, frames))
            if self.thread_budget:
                # the busy workers share the cores: the last long job gets them all as the others finish
                busy = [w for w in self._workers if w.state == "ready" and w.job is not None]
                t = max(1, self.thread_budget // max(1, len(busy)))
                at = {id(w): k for k, (w, _) in enumerate(sends)}
                for w in busy:
                    if w.threads != t:
                        w.threads = t
                        f = ({"type": "set_threads", "threads": t}, None)
                        if id(w) in at:
                            sends[at[id(w)]][1].insert(0, f)
                        else:
                            sends.append((w, [f]))
                            at[id(w)] = len(sends) - 1
            waiting = [j for j in self._queue if not j.needs_cell_ready]
            idle = sum(1 for w in self._workers if w.state in ("starting", "ready") and w.job is None)
            need = len(waiting) - idle
            while need > 0 and self._can_start(any(j.cell for j in waiting)):
                self._spawn()
                need -= 1
            starved = []
            if self._queue and not self._alive():         # no worker and none may start (memory, version)
                starved, self._queue = self._queue, []
        for j in starved:
            if not j.future.done():
                j.future.set_exception(WorkerError([{"code": "memory" if not self.incompatible else "version",
                                                     "message": self.incompatible or
                                                     "no worker fits in the free memory"}]))
        for w, frames in sends:
            try:
                with w.wlock:
                    for h, b in frames:
                        P.write_frame(w.proc.stdin, h, b)
            except (OSError, ValueError):
                pass                                      # the reader sees the death and requeues the job

    def warm(self, key: str, cell: bool, count: int, tag="warm", prio: float = 1e9) -> List[cf.Future]:
        """Queue load_station jobs at low priority so idle workers load the station (and cell) before they are
        needed. A worker that has it already returns at once."""
        blob = self._stations.get(key)
        return [self.submit("load_station", {"cell": bool(cell)}, blob, key=key, cell=False, tag=tag, prio=prio)
                for _ in range(max(0, count))]


_POOL: Optional[Pool] = None
_PLOCK = threading.Lock()


def get_pool(size: Optional[int] = None) -> Pool:
    """The process-wide pool (a kernel-as-server: workers and their loaded stations live across Generates)."""
    global _POOL
    old = None
    with _PLOCK:
        if _POOL is not None and not _POOL._closed and _POOL.env != env_fingerprint():
            old, _POOL = _POOL, None              # a LITHOCAM_* switch changed: workers with the old one go
        if _POOL is None or _POOL._closed:
            _POOL = Pool(size)
        elif size is not None and int(size) != _POOL.size:
            _POOL.size = max(1, min(MAX_WORKERS, int(size)))
        p = _POOL
    if old is not None:
        old.shutdown()
    return p


def shutdown_pool() -> None:
    global _POOL
    with _PLOCK:
        p, _POOL = _POOL, None
    if p is not None:
        p.shutdown()


atexit.register(shutdown_pool)
