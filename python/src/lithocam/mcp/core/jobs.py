# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Job runner shared by the lithocam MCP servers: start, status, cancel, result.

One heavy job runs at a time per server; the others wait in a visible queue (their position is in the status).
Progress is kept per round. The last good result of a job is kept when the job is cancelled or fails later. A job is a
success only when the Outcome its function returns says so (the typed record decides); an exception or an Outcome
with ok=False reads as failed, a cancel as cancelled. Cancel sets the job's cancel token (an object with is_set()):
it stops planning at the next check; it is not an emergency stop and it does not stop a robot.

`heavy` is the lock the running job holds. A synchronous tool that does heavy work takes it too (try_heavy), so two
heavy computations never overlap."""
from __future__ import annotations

import itertools
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Deque, Dict, List, Optional

QUEUED, RUNNING, SUCCEEDED, FAILED, CANCELLED = "queued", "running", "succeeded", "failed", "cancelled"
FINISHED = (SUCCEEDED, FAILED, CANCELLED)
CANCEL_TEXT = "Cancel stops planning at the next check. It is not an emergency stop."
PROGRESS_KEEP = 500


class UnknownJob(KeyError):
    code = "UNKNOWN_JOB"


@dataclass
class Outcome:
    """What a job function returns: ok is decided by the typed record, never by the absence of an exception."""
    ok: bool
    code: str = "OK"
    data: Any = None
    message: str = ""


@dataclass
class Job:
    id: str
    kind: str
    label: str
    fn: Callable[["Job"], Outcome]
    state: str = QUEUED
    cancel: threading.Event = field(default_factory=threading.Event)
    progress: List[dict] = field(default_factory=list)
    last_good: Optional[dict] = None
    outcome: Optional[Outcome] = None
    error: str = ""
    submitted: float = field(default_factory=time.time)
    started: Optional[float] = None
    ended: Optional[float] = None
    done: threading.Event = field(default_factory=threading.Event)

    # called by the job function
    def report(self, rec: dict) -> None:
        self.progress.append(dict(rec, t=round(time.time() - (self.started or self.submitted), 2)))
        if len(self.progress) > PROGRESS_KEEP:
            del self.progress[0:len(self.progress) - PROGRESS_KEEP]

    def keep_good(self, rec: dict) -> None:
        self.last_good = dict(rec)


class JobRunner:
    def __init__(self, history: int = 100):
        self.heavy = threading.Lock()
        self._jobs: Dict[str, Job] = {}
        self._order: List[str] = []
        self._q: Deque[Job] = deque()
        self._cv = threading.Condition()
        self._n = itertools.count(1)
        self._start = uuid.uuid4().hex[:4]
        self._history = history
        self._closed = False
        self.current: Optional[Job] = None
        self._thread = threading.Thread(target=self._loop, name="lithocam-job-runner", daemon=True)
        self._thread.start()

    # ---- submit and look
    def start(self, kind: str, fn: Callable[[Job], Outcome], label: str = "") -> Job:
        job = Job("j-{}-{:04d}".format(self._start, next(self._n)), kind, label, fn)
        with self._cv:
            self._jobs[job.id] = job
            self._order.append(job.id)
            self._q.append(job)
            while len(self._order) > self._history:                     # drop the oldest finished job
                old = next((i for i in self._order if self._jobs[i].state in FINISHED), None)
                if old is None:
                    break
                self._order.remove(old)
                del self._jobs[old]
            self._cv.notify()
        return job

    def get(self, job_id: str) -> Job:
        j = self._jobs.get(str(job_id))
        if j is None:
            raise UnknownJob("unknown job id {!r}. Known jobs: {}".format(
                str(job_id)[:60], ", ".join(self._order[-10:]) or "(none yet)"))
        return j

    def queue_position(self, job: Job) -> Optional[int]:
        with self._cv:
            return list(self._q).index(job) + 1 if job in self._q else None

    def status(self, job_id: str, with_result: bool = True) -> dict:
        j = self.get(job_id)
        out: Dict[str, Any] = {"job_id": j.id, "kind": j.kind, "state": j.state, "ok": j.state == SUCCEEDED,
                               "queue_position": self.queue_position(j), "rounds_reported": len(j.progress),
                               "progress": list(j.progress[-20:]), "last_good": j.last_good,
                               "seconds": None if j.started is None else round((j.ended or time.time()) - j.started, 2)}
        if j.state == QUEUED:
            out["waiting_behind"] = [x.id for x in ([self.current] if self.current else []) + list(self._q)
                                     if x is not j][:10]
        if j.state in FINISHED:
            out["code"] = j.outcome.code if j.outcome else "JOB_FAILED"
            out["message"] = (j.outcome.message if j.outcome else j.error)
            if with_result and j.outcome is not None:
                out["result"] = j.outcome.data
        return out

    def listing(self) -> List[dict]:
        with self._cv:
            return [{"job_id": i, "kind": self._jobs[i].kind, "state": self._jobs[i].state,
                     "queue_position": (list(self._q).index(self._jobs[i]) + 1) if self._jobs[i] in self._q else None}
                    for i in self._order]

    # ---- cancel
    def cancel(self, job_id: str) -> dict:
        j = self.get(job_id)
        with self._cv:
            if j.state == QUEUED:
                self._q.remove(j)
                self._finish(j, CANCELLED, Outcome(False, "JOB_CANCELLED", None, "cancelled before it started"))
            elif j.state == RUNNING:
                j.cancel.set()
        return {"job_id": j.id, "state": j.state, "cancel_requested": j.cancel.is_set() or j.state == CANCELLED,
                "note": CANCEL_TEXT}

    def wait(self, job_id: str, timeout: Optional[float] = None) -> bool:
        return self.get(job_id).done.wait(timeout)

    # ---- the one heavy lock for synchronous tools
    def try_heavy(self, timeout: float = 0.0) -> bool:
        return self.heavy.acquire(timeout=timeout) if timeout else self.heavy.acquire(blocking=False)

    def release_heavy(self) -> None:
        self.heavy.release()

    def close(self) -> None:
        with self._cv:
            self._closed = True
            for j in list(self._q):
                j.cancel.set()
            if self.current:
                self.current.cancel.set()
            self._cv.notify_all()

    # ---- the runner thread
    def _finish(self, j: Job, state: str, outcome: Outcome, error: str = ""):
        j.state, j.outcome, j.error, j.ended = state, outcome, error, time.time()
        j.done.set()

    def _loop(self):
        while True:
            with self._cv:
                while not self._q and not self._closed:
                    self._cv.wait()
                if self._closed:
                    return
                j = self._q.popleft()
                j.state, j.started = RUNNING, time.time()
                self.current = j
            with self.heavy:
                try:
                    out = j.fn(j)
                    if not isinstance(out, Outcome):
                        out = Outcome(False, "JOB_BAD_RESULT", None, "the job function returned no Outcome")
                    if j.cancel.is_set():
                        state = CANCELLED
                        out = Outcome(False, out.code if not out.ok and out.code != "OK" else "JOB_CANCELLED",
                                      out.data, out.message or "cancelled")
                    else:
                        state = SUCCEEDED if out.ok else FAILED
                        if state == FAILED and out.code == "OK":
                            out = Outcome(False, "JOB_FAILED", out.data, out.message)
                    self._finish(j, state, out)
                except BaseException as e:                              # the failure is the job's, not the runner's
                    cancelled = j.cancel.is_set() or type(e).__name__ == "Cancelled"
                    self._finish(j, CANCELLED if cancelled else FAILED,
                                 Outcome(False, "JOB_CANCELLED" if cancelled else getattr(e, "code", "JOB_FAILED"),
                                         None, "{}: {}".format(type(e).__name__, e)), str(e))
                finally:
                    self.current = None
