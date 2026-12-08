# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""One GPU service process for the GPU clear verdicts of every worker (FINAL_WORKFLOW step 4, LITHOCAM_GPU_SERVICE=1).

Why. With the per-process path (lithocam.gpu.clear) every worker that holds a GPU slot is one CUDA context with its
own tables; workers without a slot run Bullet alone (counter no_slot), and several contexts contend for the card.
With the service, workers stay CPU processes: one service process owns the only CUDA context, keeps one device copy
of each scene (one build per stock or scene version, shared by every worker with the same scene) and runs the
kernels for all of them, merging the concurrent requests of the same scene into one call.

What stays in the worker. Everything that decides a verdict except the kernels: the scene mirror (SceneMirror, built
from the worker's own cell and checked against Tesseract), the float64 poses, the verdict codes, the
borderline-to-Bullet rule, the 1% spot check and GPU_CLEAR_DISAGREE, the Bullet calls. The service runs exactly
ClearProblem.verdicts and SelfProblem.verdicts on the float64 poses the worker sends, so a verdict is the same as
the in-process GPU path's (the kernels are per sample; a full candidate buffer or EPA queue only sends more samples
to Bullet).

Failures. No CUDA device in the service, a device error, a dead service, a reply later than
LITHOCAM_GPU_SERVICE_TIMEOUT_S, a refused scene: the batch goes to Bullet in the worker (never a silent clear), and,
as with a GPU error in the per-process path, the worker's GPU verdicts stay off for the rest of the run (a refused
scene: for that scene only).

Channel: multiprocessing.connection (a named pipe on Windows, a Unix socket elsewhere) with a random key. The process
that first needs the service (the pool's parent, or a serial run) starts it and puts the address and key in its
environment (_LITHOCAM_GPUSVC_ADDR, _LITHOCAM_GPUSVC_KEY; no LITHOCAM_ prefix, so the pool's environment fingerprint
does not change); pool workers inherit them and never start a service of their own. The service exits when its
standard input closes (its starter ended or called stop()).

Switches: LITHOCAM_GPU_SERVICE=1 (needs LITHOCAM_GPU_CLEAR=1; default off; the per-process path stays the default).
Tuning: LITHOCAM_GPU_SERVICE_TIMEOUT_S (default 120), LITHOCAM_GPU_SERVICE_COALESCE_MS (time the service waits for
more requests before a launch, default 0), LITHOCAM_GPU_SERVICE_SCENES (scenes kept on the device, default 8).
LITHOCAM_GPU_CLEAR_RESERVE_MB applies to the service's scene builds.

Counters (gpu.clear.COUNTS, the gpu_clear group of bench.json, summed over processes). Worker side: svc_requests,
svc_rows, svc_wait_ms, svc_scene_sends, svc_fallbacks, svc_fallback_rows. Service side: svc_launches (merged calls),
svc_served, svc_served_rows, svc_merged (requests that shared a launch with another), svc_gpu_ms, svc_scene_builds,
svc_scene_build_ms, svc_refused, svc_errors.
"""
from __future__ import annotations

import atexit
import copy
import hashlib
import json
import os
import pickle
import queue
import subprocess
import sys
import tempfile
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

ENV_SWITCH = "LITHOCAM_GPU_SERVICE"
ENV_ADDR = "_LITHOCAM_GPUSVC_ADDR"
ENV_KEY = "_LITHOCAM_GPUSVC_KEY"
TIMEOUT_S = 120.0          # a reply later than this: the worker falls back (LITHOCAM_GPU_SERVICE_TIMEOUT_S)
START_TIMEOUT_S = 60.0     # the service must report its address within this
COALESCE_MS = 0.0          # extra wait for more requests before a launch (LITHOCAM_GPU_SERVICE_COALESCE_MS)
SCENES = 8                 # scenes kept on the device (LITHOCAM_GPU_SERVICE_SCENES)


class ServiceError(RuntimeError):
    """The service cannot answer (not started, no GPU path, dead, timed out, a device error)."""


class ServiceRefused(ServiceError):
    """The service will not hold this scene (GPU memory): Bullet keeps it."""


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return float(default)


def enabled() -> bool:
    """LITHOCAM_GPU_SERVICE is on and the GPU clear path is on (LITHOCAM_GPU_CLEAR=1, the CPU not forced)."""
    from . import clear
    return clear.enabled() and clear._on(ENV_SWITCH)


def _counts():
    from . import clear
    return clear.COUNTS


# ------------------------------------------------------------------------------------------------- the scene
def _strip(p):
    """A copy of a ClearProblem or SelfProblem without device arrays or run statistics (what is sent and hashed)."""
    if p is None:
        return None
    q = copy.copy(p)
    q._dev = None
    q.stats = {k: 0 for k in p.stats}
    return q


def scene_of(mirror) -> Tuple[str, tuple]:
    """(key, scene) of a SceneMirror: the problem tables the kernels read, and a digest of them. Two workers with
    the same scene get the same key and share one device copy."""
    scene = (_strip(mirror.problem), _strip(mirror.self_problem))
    return hashlib.sha256(pickle.dumps(scene, protocol=4)).hexdigest()[:32], scene


# ------------------------------------------------------------------------------------------------ the starter
_SVC: Dict = {"proc": None, "why": "", "log": None}


def _src() -> str:
    return str(Path(__file__).resolve().parents[2])        # python/src


def ensure_started(extra_env: Optional[dict] = None) -> str:
    """The service's address, starting the service from this process when none is known; '' when it could not
    start (then every batch goes to Bullet). A process that inherited the address (a pool worker) never starts one."""
    p = _SVC["proc"]
    if p is not None:
        return os.environ.get(ENV_ADDR, "") if p.poll() is None else ""
    if ENV_ADDR in os.environ:
        return os.environ[ENV_ADDR]
    key = os.urandom(32).hex()
    env = dict(os.environ)
    env[ENV_KEY] = key
    env.pop(ENV_ADDR, None)
    env["PYTHONUNBUFFERED"] = "1"
    src = _src()
    env["PYTHONPATH"] = src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env.update(extra_env or {})
    addr = ""
    try:
        log = open(os.path.join(tempfile.gettempdir(), "lithocam_gpusvc_{}.log".format(os.getpid())), "ab")
        _SVC["log"] = log
        p = subprocess.Popen([sys.executable, "-m", "lithocam.gpu.service"], stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, stderr=log, env=env, cwd=src,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        _SVC["proc"] = p
        q: "queue.Queue" = queue.Queue()
        threading.Thread(target=lambda: q.put(p.stdout.readline()), daemon=True).start()
        line = q.get(timeout=START_TIMEOUT_S)
        addr = json.loads(line.decode("utf-8"))["address"]
    except Exception as e:  # noqa: BLE001 - no service: Bullet keeps every batch
        _SVC["why"] = "the GPU service did not start: {}: {}".format(type(e).__name__, e)
        if _SVC["proc"] is not None:
            try:
                _SVC["proc"].kill()
            except OSError:
                pass
        addr = ""
    os.environ[ENV_ADDR] = addr
    os.environ[ENV_KEY] = key
    if not _SVC.get("atexit"):
        atexit.register(stop)
        _SVC["atexit"] = True
    return addr


def export_env(env: dict) -> None:
    """Put the service's address and key into a child's environment (the pool, before it starts a worker)."""
    addr = ensure_started()
    env[ENV_ADDR] = addr
    env[ENV_KEY] = os.environ.get(ENV_KEY, "")


def service_pid() -> Optional[int]:
    p = _SVC["proc"]
    return None if p is None else p.pid


def stop(timeout: float = 10.0) -> None:
    """Stop the service this process started (its standard input closes; it exits and writes its counters)."""
    reset_client()
    p = _SVC["proc"]
    if p is not None:
        try:
            p.stdin.close()
            p.wait(timeout)
        except Exception:  # noqa: BLE001
            try:
                p.kill()
            except OSError:
                pass
        _SVC["proc"] = None
        os.environ.pop(ENV_ADDR, None)
        os.environ.pop(ENV_KEY, None)
    if _SVC["log"] is not None:
        try:
            _SVC["log"].close()
        except OSError:
            pass
        _SVC["log"] = None


# ------------------------------------------------------------------------------------------------- the client
class Client:
    """One connection to the service (one per process, shared by every cell; calls are serialised)."""

    def __init__(self, address: str, key: bytes):
        from multiprocessing.connection import Client as _C
        self.timeout = max(0.1, _env_float("LITHOCAM_GPU_SERVICE_TIMEOUT_S", TIMEOUT_S))
        self.lock = threading.Lock()
        self.sent: set = set()
        self.dead = ""
        try:
            self.conn = _C(address, authkey=key)
        except Exception as e:  # noqa: BLE001
            raise ServiceError("cannot connect to the GPU service: {}: {}".format(type(e).__name__, e))
        h = self._call(("hello",))
        if not h.get("ok"):
            self._kill("the GPU service has no GPU path: {}".format(h.get("why", "")))
        self.info = h

    def _kill(self, why: str):
        self.dead = why
        try:
            self.conn.close()
        except Exception:  # noqa: BLE001
            pass
        raise ServiceError(why)

    def close(self):
        try:
            self.conn.close()
        except Exception:  # noqa: BLE001
            pass
        self.dead = self.dead or "closed"

    def _call(self, msg):
        if self.dead:
            raise ServiceError(self.dead)
        try:
            self.conn.send(msg)
            if not self.conn.poll(self.timeout):
                self._kill("no reply from the GPU service within {:.0f} s".format(self.timeout))
            return self.conn.recv()
        except ServiceError:
            raise
        except Exception as e:  # noqa: BLE001 - EOF, broken pipe: the service is gone
            self._kill("the GPU service is gone: {}: {}".format(type(e).__name__, e))

    def verdicts(self, key: str, scene, R, t, Rs, ts, contact: bool):
        """(nc, ct, snc, sct) of a batch, the same arrays as ClearProblem.verdicts and SelfProblem.verdicts (snc, sct
        None without self poses). Raises ServiceError (fall back) or ServiceRefused (the scene is not held)."""
        C = _counts()
        with self.lock:
            msg = {"op": "check", "key": key, "scene": None, "R": R, "t": t, "Rs": Rs, "ts": ts,
                   "contact": bool(contact)}
            for attempt in range(2):
                if key not in self.sent:
                    msg["scene"] = scene
                    C["svc_scene_sends"] += 1
                t0 = time.perf_counter()
                C["svc_requests"] += 1
                C["svc_rows"] += len(R)
                r = self._call(msg)
                C["svc_wait_ms"] += int(round(1000 * (time.perf_counter() - t0)))
                if r.get("need"):                       # the service dropped the scene: send it again once
                    self.sent.discard(key)
                    continue
                if "refused" in r:
                    raise ServiceRefused(r["refused"])
                if "error" in r:
                    raise ServiceError("GPU service error: " + str(r["error"]))
                self.sent.add(key)
                return r["nc"], r["ct"], r.get("snc"), r.get("sct")
            raise ServiceError("the GPU service kept dropping the scene")

    def stats(self) -> dict:
        with self.lock:
            return self._call({"op": "stats"})


_CLIENT: Optional[Client] = None
_DEAD = {"why": ""}             # why this process has no connection (not tried again in this run)


def client() -> Client:
    """This process's connection to the service (started here when no address is known). Raises ServiceError."""
    global _CLIENT
    if _CLIENT is not None:
        if _CLIENT.dead:
            raise ServiceError(_CLIENT.dead)
        return _CLIENT
    if _DEAD["why"]:
        raise ServiceError(_DEAD["why"])
    addr = ensure_started()
    if not addr:
        _DEAD["why"] = _SVC["why"] or "no GPU service address"
        raise ServiceError(_DEAD["why"])
    try:
        key = bytes.fromhex(os.environ.get(ENV_KEY, ""))
    except ValueError:
        _DEAD["why"] = "bad GPU service key"
        raise ServiceError(_DEAD["why"])
    try:
        _CLIENT = Client(addr, key)
    except ServiceError as e:
        _DEAD["why"] = str(e)
        raise
    return _CLIENT


def reset_client() -> None:
    """Forget this process's connection and any earlier failure (tests)."""
    global _CLIENT
    if _CLIENT is not None:
        _CLIENT.close()
    _CLIENT = None
    _DEAD["why"] = ""


# ------------------------------------------------------------------------------------------------ the service
class _Server:
    def __init__(self):
        self.scenes: "OrderedDict[str, tuple]" = OrderedDict()
        self.max_scenes = max(1, int(_env_float("LITHOCAM_GPU_SERVICE_SCENES", SCENES)))

    def install(self, key: str, scene, want_s: bool, contact: bool) -> Optional[str]:
        """Hold a scene on the device (None) or the reason it is refused."""
        from . import available, why_not
        from .clear import RESERVE_MB, free_mb
        C = _counts()
        P, SP = scene
        if not available():
            raise RuntimeError("no GPU path: " + why_not())
        need = P.device_bytes(contact) / 2 ** 20
        if SP is not None and want_s:
            need += SP.device_bytes() / 2 ** 20
        while len(self.scenes) >= self.max_scenes:
            self.scenes.popitem(last=False)
        fm, reserve = free_mb(), _env_float("LITHOCAM_GPU_CLEAR_RESERVE_MB", RESERVE_MB)
        if fm is not None and fm - need < reserve:
            C["svc_refused"] += 1
            return "GPU memory: {:.0f} MB free, {:.0f} MB needed, {:.0f} MB reserve".format(fm, need, reserve)
        t0 = time.perf_counter()
        P._device()
        if SP is not None:
            SP._device()
        C["svc_scene_builds"] += 1
        C["svc_scene_build_ms"] += int(round(1000 * (time.perf_counter() - t0)))
        self.scenes[key] = (P, SP)
        return None

    def handle(self, reqs: List[tuple]) -> None:
        """Answer a list of (conn, message); checks of the same scene and flags run as one call."""
        from . import available, why_not
        C = _counts()
        groups: "OrderedDict[tuple, list]" = OrderedDict()
        for c, msg in reqs:
            if isinstance(msg, tuple) and msg and msg[0] == "hello":
                ok = available()
                self._send(c, {"ok": ok, "why": "" if ok else why_not(), "pid": os.getpid(), "gpu": _gpu_line()})
                continue
            if not isinstance(msg, dict):
                self._send(c, {"error": "unknown message"})
                continue
            if msg.get("op") == "stats":
                self._send(c, dict(C))
                continue
            key = msg["key"]
            want_s = msg.get("Rs") is not None
            if key not in self.scenes:
                if msg.get("scene") is None:
                    self._send(c, {"need": True})
                    continue
                try:
                    why = self.install(key, msg["scene"], want_s, msg["contact"])
                except Exception as e:  # noqa: BLE001 - a device error: the worker falls back
                    C["svc_errors"] += 1
                    self._send(c, {"error": "{}: {}".format(type(e).__name__, str(e)[:200])})
                    continue
                if why is not None:
                    self._send(c, {"refused": why})
                    continue
            else:
                self.scenes.move_to_end(key)
            groups.setdefault((key, want_s, bool(msg["contact"])), []).append((c, msg))
        for (key, want_s, contact), g in groups.items():
            self._run(self.scenes[key], want_s, contact, g)

    def _run(self, scene, want_s: bool, contact: bool, g: list) -> None:
        C = _counts()
        P, SP = scene
        sizes = [len(m["R"]) for _, m in g]
        try:
            t0 = time.perf_counter()
            R = np.concatenate([m["R"] for _, m in g]) if len(g) > 1 else g[0][1]["R"]
            t = np.concatenate([m["t"] for _, m in g]) if len(g) > 1 else g[0][1]["t"]
            nc, ct = P.verdicts(R, t, contact=contact)
            snc = sct = None
            if want_s:
                Rs = np.concatenate([m["Rs"] for _, m in g]) if len(g) > 1 else g[0][1]["Rs"]
                ts = np.concatenate([m["ts"] for _, m in g]) if len(g) > 1 else g[0][1]["ts"]
                snc, sct = SP.verdicts(Rs, ts, contact=contact)
            ms = 1000 * (time.perf_counter() - t0)
        except Exception as e:  # noqa: BLE001 - CUDA error, device reset: every request of the call falls back
            C["svc_errors"] += 1
            for c, _ in g:
                self._send(c, {"error": "{}: {}".format(type(e).__name__, str(e)[:200])})
            return
        C["svc_launches"] += 1
        C["svc_served"] += len(g)
        C["svc_served_rows"] += int(sum(sizes))
        C["svc_gpu_ms"] += int(round(ms))
        if len(g) > 1:
            C["svc_merged"] += len(g)
        s0 = 0
        for (c, _), n in zip(g, sizes):
            r = {"nc": nc[s0:s0 + n], "ct": ct[s0:s0 + n], "merged": len(g), "gpu_ms": ms}
            if want_s:
                r["snc"], r["sct"] = snc[s0:s0 + n], sct[s0:s0 + n]
            s0 += n
            self._send(c, r)

    @staticmethod
    def _send(c, r) -> None:
        try:
            c.send(r)
        except Exception:  # noqa: BLE001 - the worker is gone; the main loop drops its connection
            pass


def _gpu_line() -> str:
    """The device the service opened, as the status bar shows it."""
    try:
        from . import devices as D
        return D.status_line()
    except Exception as e:  # noqa: BLE001 - a report line never stops the service
        return "GPU: unknown ({})".format(e)


def serve() -> None:
    """The service's main loop (python -m lithocam.gpu.service): accept workers, answer their checks, exit when
    standard input closes."""
    from multiprocessing.connection import Listener, Pipe, wait
    key = bytes.fromhex(os.environ[ENV_KEY])
    lis = Listener(authkey=key)
    sys.stdout.write(json.dumps({"address": lis.address}) + "\n")
    sys.stdout.flush()
    stop_ev = threading.Event()
    wake_r, wake_w = Pipe(duplex=False)
    wlock = threading.Lock()
    conns: list = []
    lock = threading.Lock()

    def wake():
        with wlock:
            try:
                wake_w.send_bytes(b"w")
            except Exception:  # noqa: BLE001
                pass

    def acceptor():
        while not stop_ev.is_set():
            try:
                c = lis.accept()
            except Exception:  # noqa: BLE001 - a bad key or a client gone during the handshake
                if stop_ev.is_set():
                    break
                time.sleep(0.01)
                continue
            with lock:
                conns.append(c)
            wake()

    def stdin_watch():
        try:
            while sys.stdin.buffer.read(1):
                pass
        except Exception:  # noqa: BLE001
            pass
        stop_ev.set()
        wake()

    threading.Thread(target=acceptor, daemon=True).start()
    threading.Thread(target=stdin_watch, daemon=True).start()
    from . import available
    available()                                          # Warp and the CUDA context now, not on the first request
    sys.stderr.write("[gpu service] {}\n".format(_gpu_line()))      # the opened device (the chosen one), on start
    sys.stderr.flush()
    srv = _Server()
    coalesce = max(0.0, _env_float("LITHOCAM_GPU_SERVICE_COALESCE_MS", COALESCE_MS)) / 1000.0

    def read(ready, reqs):
        for c in ready:
            if c is wake_r:
                try:
                    while wake_r.poll():
                        wake_r.recv_bytes()
                except Exception:  # noqa: BLE001
                    pass
                continue
            try:
                while c.poll():
                    reqs.append((c, c.recv()))
            except Exception:  # noqa: BLE001 - EOF: the worker ended
                with lock:
                    if c in conns:
                        conns.remove(c)
                try:
                    c.close()
                except Exception:  # noqa: BLE001
                    pass

    while not stop_ev.is_set():
        with lock:
            cs = list(conns)
        reqs: list = []
        read(wait(cs + [wake_r], timeout=1.0), reqs)
        if reqs and coalesce > 0:
            end = time.perf_counter() + coalesce
            while True:
                left = end - time.perf_counter()
                if left <= 0:
                    break
                with lock:
                    cs = [c for c in conns if all(c is not x for x, _ in reqs)]
                if not cs:
                    break
                read(wait(cs, timeout=left), reqs)
        if reqs:
            srv.handle(reqs)
    try:
        lis.close()
    except Exception:  # noqa: BLE001
        pass


if __name__ == "__main__":
    serve()
