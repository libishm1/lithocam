# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""One worker thread owns lithocam state. Calls queue in order and run one at a time, so two clients' calls never
touch the Session together and every result belongs to its own call."""
from __future__ import annotations

import concurrent.futures
import queue
import threading
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class Job:
    fn: Callable[[Any, threading.Event], Any]
    future: "concurrent.futures.Future" = field(default_factory=concurrent.futures.Future)
    cancel: threading.Event = field(default_factory=threading.Event)
    label: str = ""


class SessionWorker:
    def __init__(self, state: Any, name: str = "lithocam-session-worker"):
        self.state = state
        self._q: "queue.Queue[Any]" = queue.Queue()
        self._thread = threading.Thread(target=self._loop, name=name, daemon=True)
        self._thread.start()

    @property
    def thread_ident(self) -> int:
        return self._thread.ident or 0

    def submit(self, fn: Callable[[Any, threading.Event], Any], label: str = "") -> Job:
        job = Job(fn, label=label)
        self._q.put(job)
        return job

    def pending(self) -> int:
        return self._q.qsize()

    def close(self):
        self._q.put(None)

    def _loop(self):
        while True:
            job = self._q.get()
            if job is None:
                return
            if not job.future.set_running_or_notify_cancel():
                continue
            try:
                job.future.set_result(job.fn(self.state, job.cancel))
            except BaseException as e:          # the caller decides what the failure reads as
                job.future.set_exception(e)
