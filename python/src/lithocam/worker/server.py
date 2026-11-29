# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""The worker process: `python -m lithocam.worker`. Reads request frames on stdin, writes replies on stdout
(lithocam.worker.protocol). One job at a time; a reader thread answers status and cancel at once and ends the
process when stdin closes (the parent is gone), so a worker never outlives its studio.

stdout hygiene: before anything native is imported, the protocol stream moves to a duplicate of fd 1 and fd 1 is
pointed at stderr, so a print from Tesseract, OpenCascade or the core cannot corrupt a frame."""
from __future__ import annotations

import os
import queue
import sys
import threading
import time
import traceback


def _streams():
    """(binary protocol input, binary protocol output) on duplicates of fd 0 and fd 1. From here on fd 1 and
    sys.stdout go to stderr, and fd 0 and sys.stdin read the null device.

    Why stdin moves too: on Windows a synchronous read pending on a pipe blocks every other call on that pipe's
    file object (an isatty or fstat on stdin during an import waited until the next request arrived). The reader
    thread keeps its read pending on the duplicate, and nothing else in the process ever touches it."""
    in_fd, out_fd = os.dup(0), os.dup(1)
    nul = os.open(os.devnull, os.O_RDONLY)
    os.dup2(nul, 0)
    os.close(nul)
    os.dup2(2, 1)
    if sys.platform == "win32":
        import msvcrt
        msvcrt.setmode(in_fd, os.O_BINARY)
        msvcrt.setmode(out_fd, os.O_BINARY)
    sys.stdout = sys.stderr
    sys.stdin = open(os.devnull, "r")
    return os.fdopen(in_fd, "rb", buffering=1 << 16), os.fdopen(out_fd, "wb", buffering=1 << 16)


def startup_issue(exc: ImportError) -> dict:
    """The issue every job gets when the job module does not import: code "no_core" only for the missing compiled
    core (_lithocam, the ImportError of studio.core); any other ImportError is code "import", a plain WorkerError
    in the pool, with its trace."""
    if str(exc).startswith("_lithocam not found"):
        return {"code": "no_core", "message": "the worker cannot run jobs: {}".format(exc)}
    return {"code": "import", "message": "the worker cannot run jobs: {}: {}".format(type(exc).__name__, exc),
            "trace": "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))}


def main() -> int:
    inp, out = _streams()
    from . import protocol as P
    lock = threading.Lock()
    t_start = time.perf_counter()

    def send(header, blob=None):
        with lock:
            P.write_frame(out, header, blob)

    import lithocam
    proto = int(os.environ.get("LITHOCAM_WORKER_TEST_PROTOCOL", P.PROTOCOL))     # tests: a worker of another version
    send({"type": "hello", "protocol": proto, "pid": os.getpid(), "python": sys.version.split()[0],
          "lithocam": getattr(lithocam, "__version__", ""), "threads": os.environ.get("LITHOCAM_THREADS", "")})
    jobs: "queue.Queue" = queue.Queue()
    state = {"busy": None, "cancel": set(), "ready_s": None}

    def reader():
        while True:
            try:
                h, blob = P.read_frame(inp)
            except EOFError:
                os._exit(0)                          # the parent closed the pipe or died: leave, no orphan
            except P.ProtocolError as e:
                try:
                    send({"type": "error", "id": None, "issues": [{"code": "protocol", "message": str(e)}]})
                finally:
                    os._exit(2)
            t = h.get("type")
            if t == "cancel":
                state["cancel"].add(h.get("job"))
            elif t == "set_threads":                  # the pool re-balances the cores as jobs start and end;
                os.environ["LITHOCAM_THREADS"] = str(max(1, int(h.get("threads", 1))))   # read per native call
            elif t == "status":
                from . import sysmem
                send({"type": "result", "id": h.get("id"), "busy": state["busy"], "ready_s": state["ready_s"],
                      **sysmem.process_mb(os.getpid())})
            elif t == "shutdown":
                send({"type": "result", "id": h.get("id"), "bye": True})
                os._exit(0)
            else:
                jobs.put((h, blob))

    threading.Thread(target=reader, name="lithocam-worker-reader", daemon=True).start()
    try:
        from . import tasks                           # numpy, the core, studio.program: the start cost
        no_jobs = None
    except ImportError as e:                          # the core or a package is missing: answer, do not exit
        tasks = None
        no_jobs = startup_issue(e)
    state["ready_s"] = time.perf_counter() - t_start
    while True:
        h, blob = jobs.get()
        jid = h.get("id")
        state["busy"] = jid
        if no_jobs is not None:                       # every job gets the same typed issue
            send({"type": "error", "id": jid, "issues": [dict(no_jobs)]})
            state["busy"] = None
            continue
        try:
            if jid in state["cancel"]:
                send({"type": "error", "id": jid, "issues": [{"code": "cancelled", "message": "cancelled"}]})
                continue
            # a progress event may carry more keys (plan_spec: "spec", "early"; protocol 1, additive)
            rh, rb = tasks.handle(h, blob, cancelled=lambda j=jid: j in state["cancel"],
                                  progress=lambda step, text, j=jid, **extra: send(dict(
                                      extra, type="progress", id=j, step=step, text=text)))
            rh = dict(rh, type="result", id=jid)
            send(rh, rb)
        except tasks.JobCancelled:
            send({"type": "error", "id": jid, "issues": [{"code": "cancelled", "message": "cancelled"}]})
        except Exception as e:   # noqa: BLE001 - every failure goes back as an issue, the worker stays up
            send({"type": "error", "id": jid, "issues": [{"code": type(e).__name__, "message": str(e),
                                                          "trace": traceback.format_exc()}]})
        finally:
            state["busy"] = None
            state["cancel"].discard(jid)
