# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Drive a vendored plug-in post (the RobotPost class interface) with a lithocam record stream.

A plug-in post is a Python file with a class `RobotPost` and the calls ProgStart, ProgFinish, ProgSave, MoveJ,
MoveL, MoveC, setFrame, setTool, setSpeed, setSpeedJoints, setAcceleration, setAccelerationJoints, setZoneData,
Pause, setDO, waitDI, RunCode and RunMessage. The vendored set (vendor/, Apache-2.0, see vendor/NOTICE) follows the
conventions of its toolbox vendor/robodk.py:
  poses   4x4 `Mat` in mm, the TCP in the active frame (setFrame) with the active tool (setTool)
  joints  a list in degrees (mm for linear axes); external axes follow the six arm joints
  conf    [rear, lower arm, flip] flags or None (posts fall back to their default configuration)
  speeds  setSpeed mm/s, setSpeedJoints deg/s, setAcceleration mm/s2, setAccelerationJoints deg/s2
  zone    setZoneData(mm); a negative value is an exact stop
  pause   Pause(ms); a value <= 0 (or < 0, per post) stops until the operator continues
  I/O     setDO(port or name, 1/0 or text), waitDI(port or name, 1/0 or text, timeout_ms=-1)

Each run loads robodk.py and the post afresh (the posts keep class-level lists that would leak between runs) in a
sandbox: the module's imports go through a guard that gives stub modules for subprocess (nothing runs), socket and
ftplib (refuse), tkinter (refuses: no dialogs), time, datetime, uuid and gzip (a fixed clock, numbered ids and
gzip without a time stamp, so the same records give the same bytes) and the RoboDK API module robolink (absent from
the vendored repository; a stub with no station). Files may be written only inside the run's temporary folder,
text files as UTF-8 with LF line ends. print() and input() never reach the console. The guard keeps a post from
opening dialogs, sockets or processes by accident; it is not a security boundary for untrusted code: plug-in posts
run as user code (docs/POSTPROCESSORS.md).

Round 7 (decision 2): every run is its own process (_isolated): a fresh working and temp folder inside the run's
tree, a minimal environment, no inherited handles, a time limit. lithocam reads back only the files of the output
folder and removes the tree (a tree that stays is a refusal naming its files).

Round 8 (decision A, threat model): neither the in-process guard nor the child process is a security boundary
(Python cannot be sandboxed in-process; the child runs as the same user). The guard is a bug-catcher: it stops a post
that opens a dialog, a socket or a file outside its folder by accident. The PARENT is the authority and trusts
nothing the child reports: it computes itself what it gave the post (_expected: the native code lines, the I/O
calls, the program name, its own warnings), reads the post's size limit from the post's source (_page_limit), lists
the run's tree and reads every produced file itself (_collect, _unexpected), checks their bytes (_check_bytes) and
the code lines (_check_code); posts_compat.post_program then runs the read-back. A file it did not expect, or a
report that differs from its own, refuses. The child's warnings, log and blocked calls are display text only.
Decision B: the vendored posts and robodk.py are pinned by SHA-256 (vendor/SHA256SUMS); a modified file is refused
and the child runs the exact bytes the parent checked. A user plug-in post is code: lithocam verifies its output but
cannot contain a malicious post (SECURITY.md).
"""
from __future__ import annotations

import builtins
import codecs as _real_codecs
import datetime as _real_datetime
import gzip as _real_gzip
import io as _io
import math
import os as _real_os
import pathlib as _real_pathlib
import re
import subprocess as _real_subprocess
import tempfile
import time as _real_time
import types
import uuid as _real_uuid
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from .. import cell_io

# Windows variables the vendored posts read with os.getenv; used only where the variable is not set (docs/PLATFORMS.md)
_WINDOWS_ENV_PLACEHOLDERS = {"APPDATA": "C:/Users/user/AppData/Roaming", "HOMEPATH": "/Users/user",
                             "USERPROFILE": "C:/Users/user", "LOCALAPPDATA": "C:/Users/user/AppData/Local"}
from ..post import (PROCESS_KINDS, Rec, RecordNotPosted, _gripper_call, _krl_ops, _rapid_ops, _table_ops, _ur_ops,
                    ascii_text)
from ..post import (PROCESS_KINDS, Rec, _krl_ops, _rapid_ops, _ur_ops, load_header_lines, payload,  # noqa: E402
                    payload_unverified)

# plug-in posts that write no comment into any file they save, with why (wiresaw fixes 10, finding 5: every comment,
# the payload warning among them, was absent from Main.txt)
COMMENTLESS_POSTS = {"allen_bradley_logix5000": "writes no comments (every comment record is absent from the files "
                                                "it saves)"}
# comment words (upper case) a commentless post cannot drop: the program is refused (wiresaw fixes 11)
COMMENTLESS_MUST_CARRY = ("SIMULATION ONLY", "PAYLOAD", "PLACEHOLDER", "WARNING", "LOAD DIAGRAM", "NOT FOR MACHINING")

VENDOR = Path(__file__).resolve().parent / "vendor"
DEFAULT_STAMP = _real_datetime.datetime(2026, 1, 1, 0, 0, 0)   # the fixed clock the posts read (dates in headers)


class PostSandboxError(RuntimeError):
    """A plug-in post tried something the sandbox does not allow (dialog, network, write outside its folder)."""


class PostFailed(PostSandboxError, ValueError):
    """A plug-in post (vendored or user) or lithocam's driving of it raised an unexpected exception (IndexError,
    PermissionError, ...): a refusal with the reason. The post's sandbox folder is removed; no program is handed out
    (audit 2026-12-05: staubli_s6 at 3000 moves, gsk at 999 moves). A ValueError too, so every caller that refuses a
    post on ValueError refuses this one."""


@dataclass
class PostResult:
    """What a plug-in post saved: every file (relative path -> bytes), the main program file, and notes."""
    post: str
    files: Dict[str, bytes]
    main: str
    warnings: List[str] = field(default_factory=list)
    log: List[str] = field(default_factory=list)        # the post's own prints and LOG text
    blocked: List[str] = field(default_factory=list)    # calls the sandbox swallowed (editors, compilers, uploads)
    readback: str = "none"                              # "PASS", "FAIL: ..." or "none" (no parser)
    io_calls: List[tuple] = field(default_factory=list)  # (setDO|waitDI, port, value) in the order posted
    # the post's own program size limit (its MAX_LINES_X_PROG: lines per file before it pages, or for the UR posts
    # before RoboDK streams), None when the post states none (unknown)
    page_limit: Optional[float] = None
    # owner decision 2026-12-06 (folder mode): how a SIMULATION ONLY program of a post that cannot keep the _SIMONLY
    # mark in its files loses it (sim_lost); such files are saved only into a folder <program>_SIMONLY with
    # SIMULATION_ONLY.txt (studio.api._write_sim_folder). "" when the files keep the marks
    sim_folder: str = ""

    def text(self, path: Optional[str] = None) -> str:
        return self.files[path or self.main].decode("utf-8", errors="replace")

    def texts(self) -> List[str]:
        """Text of every file, main file first."""
        return [self.text()] + [self.text(p) for p in self.files if p != self.main]


# ================================================================ sandbox
_CODE: Dict[Path, tuple] = {}


def _code(path: Path, src: Optional[bytes] = None):
    if src is not None:          # the bytes the parent read and checked (decision B), never the file again
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            return compile(src.decode("utf-8", errors="replace"), str(path), "exec")
    st = path.stat()
    key = (st.st_mtime_ns, st.st_size)
    hit = _CODE.get(path)
    if hit is None or hit[0] != key:
        src = path.read_text(encoding="utf-8", errors="replace")
        with warnings.catch_warnings():       # upstream strings such as '\WObj' keep their backslash either way
            warnings.simplefilter("ignore", SyntaxWarning)
            hit = (key, compile(src, str(path), "exec"))
        _CODE[path] = hit
    return hit[1]


def _module(name: str, attrs: Dict[str, object]) -> types.ModuleType:
    m = types.ModuleType(name)
    m.__dict__.update(attrs)
    return m


def _copy(mod: types.ModuleType, name: Optional[str] = None) -> types.ModuleType:
    m = types.ModuleType(name or mod.__name__)
    m.__dict__.update({k: v for k, v in mod.__dict__.items() if not k.startswith("__") or k == "__doc__"})
    return m


def _sandbox_pathlib(sb) -> types.ModuleType:
    """pathlib for a post: Path opens through the sandbox's open (writes inside its output folder only, every file
    tracked and closed on exit); touch, mkdir, unlink, rmdir, rename, replace, chmod and links are checked the same
    way. Reading anywhere stays allowed."""
    base = type(_real_pathlib.Path())

    class SandboxPath(base):
        def open(self, mode="r", buffering=-1, encoding=None, errors=None, newline=None):
            return sb._open(_real_os.fspath(self), mode, buffering, encoding, errors, newline)

        def write_text(self, data, encoding=None, errors=None, newline=None):
            with self.open("w", encoding=encoding, errors=errors, newline=newline) as f:
                return f.write(data)

        def write_bytes(self, data):
            with self.open("wb") as f:
                return f.write(memoryview(data))

        def read_text(self, encoding=None, errors=None):
            with self.open("r", encoding=encoding, errors=errors) as f:
                return f.read()

        def read_bytes(self):
            with self.open("rb") as f:
                return f.read()

    def checked(name, n_paths=1):
        real = getattr(base, name)

        def f(self, *a, **k):
            sb._inside(self)
            for p in a[:n_paths - 1]:
                sb._inside(p)
            return real(self, *a, **k)
        f.__name__ = name
        return f

    for nm in ("touch", "mkdir", "unlink", "rmdir", "chmod", "lchmod"):
        if hasattr(base, nm):
            setattr(SandboxPath, nm, checked(nm))
    for nm in ("rename", "replace", "symlink_to", "hardlink_to"):
        if hasattr(base, nm):
            setattr(SandboxPath, nm, checked(nm, 2))
    m = _copy(_real_pathlib, "pathlib")
    m.Path = SandboxPath
    setattr(m, base.__name__, SandboxPath)
    return m


class _FakeProcess:
    def __init__(self, *a, **k):
        self.args = a[0] if a else k.get("args")
        self.returncode = 0
        self.stdout = _io.StringIO("") if k.get("universal_newlines") or k.get("text") else _io.BytesIO(b"")
        self.stderr = None
        self.pid = 0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def wait(self, *a, **k):
        return 0

    def poll(self):
        return 0

    def communicate(self, *a, **k):
        return ("", "") if isinstance(self.stdout, _io.StringIO) else (b"", b"")

    def kill(self):
        pass

    terminate = kill


class Sandbox:
    """Builtins and stub modules for one post run, writing only inside `outdir`."""

    DENY = {"pysftp", "paramiko", "DobotDllType", "urllib", "http", "requests", "ctypes",
            "webbrowser", "multiprocessing", "smtplib", "telnetlib", "asyncio", "shutil", "tempfile",
            # modules with their own way to write a file or a descriptor (audit 2026-12-06 round 5: nt.open, bz2,
            # lzma, zipfile, tarfile, sqlite3 and logging.FileHandler wrote outside the folder). No vendored post
            # imports them (test_vendored_posts_use_only_the_known_modules_and_file_calls)
            "nt", "posix", "_ctypes", "bz2", "_bz2", "lzma", "_lzma", "zipfile", "tarfile", "sqlite3", "_sqlite3",
            "dbm", "shelve", "logging", "mmap", "msvcrt", "_winapi", "_posixsubprocess", "zipimport", "pickle",
            "marshal", "importlib", "runpy", "code", "pty", "fcntl", "resource", "signal"}

    def __init__(self, outdir: Path, stamp: _real_datetime.datetime = DEFAULT_STAMP):
        self.outdir = Path(outdir).resolve()
        self.stamp = stamp
        self.log: List[str] = []
        self.blocked: List[str] = []
        self._uuid_n = 0
        self._files: list = []          # every file object the post opened: closed before the folder is removed
        self._fds: List[int] = []       # every descriptor the post opened with os.open and has not closed
        self.modules: Dict[str, types.ModuleType] = {}
        self._build_stubs()
        self.builtins = dict(builtins.__dict__)
        self.builtins.update({"__import__": self._import, "open": self._open, "print": self._print,
                              "input": self._input, "exit": self._exit, "quit": self._exit})
        # `import builtins` gives the same guarded open (audit 2026-12-05 round 4: every way to open a file)
        self.modules["builtins"] = _module("builtins", self.builtins)
        self._seal()

    REAL_IO = ("os", "sys", "io", "_io", "builtins", "codecs", "pathlib", "gzip", "subprocess", "socket")

    def _seal(self):
        """The stub modules are copies of the real ones and kept their module attributes (io._io, os.sys,
        codecs.builtins, pathlib.os, gzip.builtins: the real open again). Each such attribute is the sandbox's own
        module, or is removed when it names a denied module. sys.modules shows the sandbox's modules only. This is a
        bug-catcher, not a security boundary (decision A): the parent checks every output itself."""
        import sys as _sys
        s = _copy(_sys, "sys")
        s.modules = self.modules
        self.modules["sys"] = s
        for m in list(self.modules.values()):
            if m is self.modules.get("robodk"):
                continue
            for k, v in list(vars(m).items()):
                if not isinstance(v, types.ModuleType) or v is m:
                    continue
                top = v.__name__.split(".")[0]
                if v.__name__ in self.modules:
                    setattr(m, k, self.modules[v.__name__])
                elif top in self.DENY or top in self.REAL_IO:
                    delattr(m, k)

    # ------------------------------------------------------------ builtins
    def _print(self, *args, sep=" ", end="\n", file=None, flush=False):
        self.log.append(sep.join(str(a) for a in args) + ("" if end == "\n" else end))

    def _input(self, *a, **k):
        raise PostSandboxError("the post asked for console input")

    def _exit(self, *a, **k):
        raise PostSandboxError("the post called exit()")

    def _inside(self, path) -> Path:
        p = Path(_real_os.fspath(path))
        if not p.is_absolute():
            raise PostSandboxError("the post writes to a relative path '{}'".format(p))
        p = p.resolve()
        if p != self.outdir and self.outdir not in p.parents:
            raise PostSandboxError("the post writes outside its output folder: {}".format(p))
        return p

    def _open(self, file, mode="r", buffering=-1, encoding=None, errors=None, newline=None, closefd=True,
              opener=None):
        if isinstance(file, int):
            raise PostSandboxError("the post opens a file descriptor")
        if any(c in mode for c in "wax+"):
            self._inside(file)
            if "b" not in mode:
                encoding = encoding or "utf-8"
                newline = "\n" if newline is None else newline
        elif "b" not in mode:
            encoding = encoding or "utf-8"
        return self._track(builtins.open(file, mode, buffering, encoding, errors, newline, closefd, opener))

    def _track(self, f):
        self._files.append(f)
        return f

    def close_all(self):
        """Close every file the post opened and left open (a post that fails between open and close keeps the
        handle, and Windows will not delete an open file): file objects, then os.open descriptors."""
        for f in reversed(self._files):
            try:
                f.close()
            except Exception:       # a half-written gzip or text wrapper: the handle is what matters
                try:
                    getattr(f, "fileobj", None) and f.fileobj.close()
                except Exception:
                    pass
        self._files.clear()
        for fd in reversed(self._fds):
            try:
                _real_os.close(fd)
            except OSError:
                pass
        self._fds.clear()

    @staticmethod
    def _writes(mode) -> bool:
        return any(c in str(mode) for c in "wax+")

    def _io_open(self, file, mode="r", buffering=-1, encoding=None, errors=None, newline=None, closefd=True,
                 opener=None):
        """io.open and _io.open: the guarded builtin open (writes inside the output folder only, tracked)."""
        return self._open(file, mode, buffering, encoding, errors, newline, closefd, opener)

    def _file_io(self, file, mode="r", closefd=True, opener=None):
        if isinstance(file, int):
            raise PostSandboxError("the post opens a file descriptor")
        if self._writes(mode):
            self._inside(file)
        return self._track(_io.FileIO(file, mode, closefd, opener))

    def _codecs_open(self, filename, mode="r", encoding=None, errors="strict", buffering=-1):
        """codecs.open through the guarded open (as codecs.open itself: binary file, a StreamReaderWriter around it)."""
        if encoding is not None and "b" not in mode:
            mode = mode + "b"
        f = self._open(filename, mode, buffering)
        if encoding is None:
            return f
        info = _real_codecs.lookup(encoding)
        srw = _real_codecs.StreamReaderWriter(f, info.streamreader, info.streamwriter, errors)
        srw.encoding = encoding
        return self._track(srw)

    def _os_open(self, path, flags, mode=0o777, *, dir_fd=None):
        if dir_fd is not None:
            raise PostSandboxError("the post opens a file relative to a folder descriptor")
        if flags & (_real_os.O_WRONLY | _real_os.O_RDWR | _real_os.O_CREAT | _real_os.O_TRUNC | _real_os.O_APPEND):
            self._inside(path)
        fd = _real_os.open(path, flags, mode)
        self._fds.append(fd)
        return fd

    def _os_close(self, fd):
        _real_os.close(fd)
        if fd in self._fds:
            self._fds.remove(fd)

    def _os_fdopen(self, fd, *a, **k):
        if fd not in self._fds:
            raise PostSandboxError("the post opens a file descriptor it did not open")
        f = self._track(_io.open(fd, *a, **k))
        if k.get("closefd", True) and (len(a) < 6 or a[5]):
            self._fds.remove(fd)            # the file object owns the descriptor now (closed with it)
        return f

    def _import(self, name, globals=None, locals=None, fromlist=(), level=0):
        if level:
            raise ImportError("relative import in a plug-in post")
        top = name.split(".")[0]
        if name in self.modules or top in self.modules:
            if fromlist or "." not in name:
                return self.modules.get(name, self.modules[top])
            return self.modules[top]
        if top in self.DENY:
            raise ImportError("module '{}' is not available to plug-in posts in lithocam".format(top))
        return builtins.__import__(name, globals, locals, fromlist, level)

    # ------------------------------------------------------------ stubs
    def _blocked(self, what: str):
        self.blocked.append(what)

    def _build_stubs(self):
        sb = self

        def popen(*a, **k):
            sb._blocked("process: {}".format(a[0] if a else k.get("args")))
            return _FakeProcess(*a, **k)

        def run(*a, **k):
            sb._blocked("process: {}".format(a[0] if a else k.get("args")))
            return _real_subprocess.CompletedProcess(a[0] if a else k.get("args"), 0, "", "")

        def call(*a, **k):
            sb._blocked("process: {}".format(a[0] if a else k.get("args")))
            return 0

        def check_output(*a, **k):
            sb._blocked("process: {}".format(a[0] if a else k.get("args")))
            return "" if k.get("universal_newlines") or k.get("text") else b""

        self.modules["subprocess"] = _module("subprocess", {
            "Popen": popen, "run": run, "call": call, "check_call": call, "check_output": check_output,
            "PIPE": _real_subprocess.PIPE, "STDOUT": _real_subprocess.STDOUT, "DEVNULL": _real_subprocess.DEVNULL,
            "CalledProcessError": _real_subprocess.CalledProcessError,
            "CompletedProcess": _real_subprocess.CompletedProcess})

        def no_net(*a, **k):
            raise PostSandboxError("the post opened a network connection")

        self.modules["socket"] = _module("socket", {
            "socket": no_net, "create_connection": no_net, "AF_INET": 2, "SOCK_STREAM": 1, "timeout": OSError,
            "error": OSError, "gethostname": lambda: "localhost"})
        self.modules["ftplib"] = _module("ftplib", {"FTP": no_net, "FTP_TLS": no_net,
                                                    "all_errors": (PostSandboxError, OSError, EOFError)})

        def no_gui(*a, **k):
            raise PostSandboxError("the post opened a dialog window")

        fd = _module("tkinter.filedialog", {"askdirectory": no_gui, "asksaveasfile": no_gui,
                                            "asksaveasfilename": no_gui, "askopenfilename": no_gui,
                                            "askopenfile": no_gui})
        tk = _module("tkinter", {"Tk": no_gui, "Frame": no_gui, "Label": no_gui, "Button": no_gui, "Entry": no_gui,
                                 "filedialog": fd})
        for k in ("tkinter", "Tkinter"):
            self.modules[k] = tk
        self.modules["tkinter.filedialog"] = fd
        self.modules["tkFileDialog"] = fd

        # os: real paths and listing; no processes, no editors, no writes outside the output folder
        o = _copy(_real_os, "os")
        o.path = _real_os.path

        def startfile(path, *a, **k):
            sb._blocked("open with the default application: {}".format(Path(path).name))

        def refuse(what):
            def f(*a, **k):
                raise PostSandboxError("the post called os.{}".format(what))
            return f

        def getenv(key, default=None):
            # The posts were written for Windows and build paths from APPDATA and HOMEPATH at import (Dobot). Where
            # those are not set (Linux, macOS) the post gets a fixed placeholder instead of None; Windows is unchanged.
            v = _real_os.environ.get(key)
            return v if v is not None else _WINDOWS_ENV_PLACEHOLDERS.get(key, default)

        o.startfile = startfile
        o.getenv = getenv
        for k in ("system", "popen", "chdir", "kill", "execv", "execve", "execl", "execlp", "execvp", "spawnl",
                  "spawnv", "spawnve", "fork", "putenv", "unsetenv", "chmod", "symlink", "link",
                  # a copied descriptor is not tracked and kept the folder open (audit round 5: os.dup)
                  "dup", "dup2", "pipe", "mkfifo", "mknod", "chown", "lchown", "lchmod", "chroot", "forkpty",
                  "posix_spawn", "posix_spawnp", "spawnle", "spawnlp", "spawnlpe", "spawnvp", "spawnvpe", "execle",
                  "execlpe", "execvpe", "fchmod", "fchown", "ftruncate", "kill", "killpg", "abort", "_exit"):
            setattr(o, k, refuse(k))

        def guarded(fn, n_paths=1):
            def f(*a, **k):
                for p in a[:n_paths]:
                    sb._inside(p)
                return fn(*a, **k)
            return f

        for k in ("remove", "unlink", "rmdir", "mkdir", "makedirs", "removedirs"):
            setattr(o, k, guarded(getattr(_real_os, k)))
        for k in ("rename", "replace"):
            setattr(o, k, guarded(getattr(_real_os, k), 2))
        for k in ("truncate", "utime"):
            setattr(o, k, guarded(getattr(_real_os, k)))
        # os.open: writes inside the output folder only, the descriptor tracked and closed on every exit
        o.open, o.close, o.fdopen = sb._os_open, sb._os_close, sb._os_fdopen
        self.modules["os"] = o

        # every other way to open a file goes through the same guard (audit 2026-12-05 round 4): io.open, _io.open,
        # io.FileIO, codecs.open and pathlib.Path (open, write_text, write_bytes, touch and the path changes)
        for nm, src in (("io", _io), ("_io", _io)):
            m = _copy(src, nm)
            m.open, m.FileIO = sb._io_open, sb._file_io
            self.modules[nm] = m
        c = _copy(_real_codecs, "codecs")
        c.open = sb._codecs_open
        self.modules["codecs"] = c
        self.modules["pathlib"] = _sandbox_pathlib(sb)

        # a fixed clock: dates in program headers do not change the bytes from run to run
        stamp = self.stamp
        epoch = stamp.replace(tzinfo=_real_datetime.timezone.utc).timestamp()
        t = _copy(_real_time, "time")
        t.time = lambda: epoch
        t.time_ns = lambda: int(epoch * 1e9)
        t.localtime = lambda s=None: _real_time.gmtime(epoch if s is None else s)
        t.gmtime = lambda s=None: _real_time.gmtime(epoch if s is None else s)
        t.ctime = lambda s=None: _real_time.asctime(_real_time.gmtime(epoch if s is None else s))
        t.asctime = lambda tt=None: _real_time.asctime(tt or _real_time.gmtime(epoch))
        t.strftime = lambda fmt, tt=None: _real_time.strftime(fmt, tt or _real_time.gmtime(epoch))
        t.sleep = lambda s: sb._blocked("sleep {} s".format(s))
        self.modules["time"] = t

        class FixedDateTime(_real_datetime.datetime):
            @classmethod
            def now(cls, tz=None):
                return cls(*stamp.timetuple()[:6])

            @classmethod
            def today(cls):
                return cls(*stamp.timetuple()[:6])

            @classmethod
            def utcnow(cls):
                return cls(*stamp.timetuple()[:6])

        class FixedDate(_real_datetime.date):
            @classmethod
            def today(cls):
                return cls(stamp.year, stamp.month, stamp.day)

        d = _copy(_real_datetime, "datetime")
        d.datetime = FixedDateTime
        d.date = FixedDate
        self.modules["datetime"] = d

        u = _copy(_real_uuid, "uuid")

        def uuid4():
            sb._uuid_n += 1
            return _real_uuid.uuid5(_real_uuid.NAMESPACE_URL, "lithocam-post:{}".format(sb._uuid_n))

        u.uuid4 = uuid4
        u.uuid1 = uuid4
        self.modules["uuid"] = u

        g = _copy(_real_gzip, "gzip")

        def gz_open(filename, mode="rb", compresslevel=9, encoding=None, errors=None, newline=None):
            if any(c in mode for c in "wax+"):
                sb._inside(filename)
            raw = sb._track(_real_gzip.GzipFile(filename=_real_os.fspath(filename), mode=mode.replace("t", ""),
                                                compresslevel=compresslevel, mtime=0))
            if "t" in mode:
                return sb._track(_io.TextIOWrapper(raw, encoding or "utf-8", errors,
                                                   "\n" if newline is None else newline))
            return raw

        def gz_file(filename=None, mode=None, compresslevel=9, fileobj=None, mtime=None):
            if filename is not None and mode and any(c in mode for c in "wax+"):
                sb._inside(filename)
            return sb._track(_real_gzip.GzipFile(filename, mode, compresslevel, fileobj,
                                                 0 if mtime is None else mtime))

        g.open = gz_open
        g.GzipFile = gz_file
        g.compress = lambda data, compresslevel=9, mtime=None: _real_gzip.compress(data, compresslevel, mtime=0)
        self.modules["gzip"] = g

        # the RoboDK API module is not part of the vendored repository: a station with nothing in it
        class _Item:
            def __init__(self, name="", kind=-1):
                self._name = name

            def Valid(self):
                return False

            def Name(self):
                return self._name

            def ConnectionParams(self):
                return ["ROBOT_IP", 0, "", "", ""]

            def InstructionListJoints(self, *a, **k):
                return "no RoboDK station: the joint list file is not written", [], -1

            def __getattr__(self, attr):
                def f(*a, **k):
                    sb._blocked("RoboDK API: Item.{}".format(attr))
                    return None
                return f

        class Robolink:
            def __init__(self, *a, **k):
                pass

            def Item(self, name="", itemtype=-1):
                return _Item(name, itemtype)

            def ShowMessage(self, msg, *a, **k):
                sb._blocked("RoboDK API: ShowMessage {}".format(msg))

            def __getattr__(self, attr):
                def f(*a, **k):
                    sb._blocked("RoboDK API: {}".format(attr))
                    return None
                return f

        rl = {"Robolink": Robolink}
        for i, n in enumerate(("ANY", "STATION", "ROBOT", "FRAME", "TOOL", "OBJECT", "TARGET", "CURVE", "PROGRAM",
                               "INSTRUCTION", "PROGRAM_PYTHON", "MACHINING", "BALLBARVALIDATION",
                               "CALIBPROJECT", "VALID_ISO9283")):
            rl["ITEM_TYPE_" + n] = i - 1
        self.modules["robolink"] = _module("robolink", rl)

    # ------------------------------------------------------------ loading
    def load(self, path: Path, name: str, src: Optional[bytes] = None) -> types.ModuleType:
        m = types.ModuleType(name)
        m.__file__ = str(path)
        m.__dict__["__builtins__"] = self.builtins
        exec(_code(path, src), m.__dict__)
        return m

    def load_robodk(self, src: Optional[bytes] = None) -> types.ModuleType:
        rd = self.load(VENDOR / "robodk.py", "robodk", src)
        sb = self

        def mbox(msg, *a, **k):
            sb._blocked("message box: {}".format(str(msg).splitlines()[0][:80] if msg else ""))
            return None          # as if the user pressed Cancel

        def dialog(*a, **k):
            raise PostSandboxError("the post asked for a file dialog")

        def upload(*a, **k):
            raise PostSandboxError("the post tried to upload a program")

        rd.mbox = mbox
        rd.getSaveFile = dialog
        rd.getOpenFile = dialog
        for k in ("UploadFTP", "UploadFileFTP", "UploadDirFTP", "RemoveFileFTP", "RemoveDirFTP"):
            setattr(rd, k, upload)
        rd.pause = lambda s: sb._blocked("pause {} s".format(s))
        rd.Pose_2_UR = _robust_rotvec(rd.Pose_2_UR)
        self.modules["robodk"] = rd
        return rd


# The rotation-vector conversion of robodk.py and of the UR and AUBO posts divides by the length of the skew part of
# the rotation, which is zero at exactly 180 degrees (a tool pointing down in a base turned by 180 degrees): a
# ZeroDivisionError. The adapter wraps these functions: the original result everywhere else, lithocam.post.rotvec
# (the axis from the symmetric part) at 180 degrees. The vendored files stay unchanged.
ROTVEC_FUNCTIONS = ("pose_2_ur", "Pose_2_UR")


def _robust_rotvec(original):
    from ..post import rotvec

    def pose_2_ur(pose):
        try:
            return original(pose)
        except ZeroDivisionError:
            R = np.array([[float(pose[i, j]) for j in range(3)] for i in range(3)])
            v = rotvec(R)
            return [pose[0, 3], pose[1, 3], pose[2, 3], float(v[0]), float(v[1]), float(v[2])]
    pose_2_ur.__wrapped__ = original
    return pose_2_ur


# ================================================================ record stream -> post calls
def _ascii(s) -> str:
    """Comment and message text in plain ASCII (controllers differ in their code pages): post.ascii_text, the same
    letters as lithocam's own writers ('90° café' -> '90deg cafe')."""
    return ascii_text(str(s).replace("\n", " ").replace("\r", " ")).replace('"', "'")


def _safe_name(name: str) -> str:
    n = re.sub(r"[^A-Za-z0-9_]", "_", str(name)) or "lithocam"
    return n if n[0].isalpha() else "P" + n


def _name_2_id(name: str) -> int:
    """The tool or frame number the way the posts expect it: the trailing number of the name, else -1."""
    words = str(name).split()
    return int(words[-1]) if words and words[-1].isdigit() else -1


def _uses_e1(recs) -> bool:
    from ..post import axes_used
    return "e1" in axes_used(recs)


def _n_ext(recs) -> int:
    """External axes the records write (lithocam.post.axes_used, end and via points; their roles are declared and checked
    by require_external_axes): 0, 1 (E1) or 2 (E1 and E2). E2 with no E1 is refused: a plug-in post writes the axes in
    order, and E1 is never a default."""
    from ..post import axes_used
    axes = axes_used(recs)
    if axes == ("e2",):
        raise ValueError("not posted: the records carry E2 values and no E1; a plug-in post writes E1 before E2 and "
                         "lithocam writes no default E1")
    return len(axes)


class _Driver:
    def __init__(self, robot, rd, info, opt: Dict, warnings: List[str]):
        self.robot = robot
        self.rd = rd
        self.info = info
        self.opt = opt
        self.warn = warnings
        self.B_inv = np.linalg.inv(np.asarray(opt.get("base_frame", np.eye(4)), dtype=float))
        self.jmax = float(opt.get("joint_speed_max", 1.0))             # rad/s for joint speed fractions
        self.native = info.native if info is not None else None
        self.zone = None
        self.v = None
        self.vj = None
        self.n_ext = _n_ext(opt.get("_recs", []))
        self.conf = opt.get("conf")                                    # callable q (rad) -> conf flags, or None
        self.io_calls: List[tuple] = []
        self.at = (0, "start")                                         # (index, kind) of the record being posted
        first = (opt.get("_recs") or [None])[0]
        self.sim = first is not None and str(first.data.get("name", "")).endswith("_SIMONLY")   # simulation only
        self.codes: List[tuple] = []                                   # (at, code) given to RunCode as code

    # ------------------------------------------------------------ conversions
    def mat(self, T_m, base=True) -> object:
        T = np.asarray(T_m, dtype=float)
        if base:
            T = self.B_inv @ T
        rows = [[float(T[i, j]) * (1000.0 if j == 3 and i < 3 else 1.0) for j in range(4)] for i in range(4)]
        return self.rd.Mat(rows)

    def joints(self, d) -> List[float]:
        q = [math.degrees(float(v)) for v in d["q"]]
        for k in ("e1", "e2")[:self.n_ext]:   # the planned values (run_post refused a motion without them): no default
            if d.get(k) is None:
                raise ValueError("a motion without its planned {} reached the post".format(k.upper()))
            q.append(float(d[k]))
        return q

    def conf_of(self, d):
        if d.get("conf") is not None:
            return list(d["conf"])
        return list(self.conf(d["q"])) if callable(self.conf) else None

    # ------------------------------------------------------------ calls
    ALIASES = {"setSpeed": "Speed", "Pause": "Delay", "setAcceleration": "Acceleration"}   # older post interface

    def name(self) -> str:
        return self.info.name if self.info else "post"

    def ident(self, what: str, value) -> str:
        """An identifier (I/O port or signal name, routine name, native code): ASCII or the record is refused, never
        changed (round 8: a plug-in post wrote 'pièce' and '出1' as they were)."""
        if not str(value).isascii():
            raise RecordNotPosted(self.name(), self.at[0], self.at[1], "has the {} '{}': identifiers must be ASCII "
                                                                       "for the plug-in post".format(what, value))
        return value

    def call(self, method: str, *args):
        if method in ("setDO", "waitDI"):
            self.ident("I/O name", args[0])
        f = getattr(self.robot, method, None) or getattr(self.robot, self.ALIASES.get(method, ""), None)
        if f is None:
            self.warn.append("{}: the post has no {}()".format(self.name(), method))
            return False
        f(*args)
        if method in ("setDO", "waitDI"):
            self.io_calls.append((method, args[0], bool(args[1])))
        return True

    def text(self, s) -> str:
        """Comment and message text in ASCII (_ascii); each changed text is logged in the warnings, as the native
        writers log it (post.ascii_program)."""
        t = _ascii(s)
        if t != str(s).replace("\n", " ").replace("\r", " "):
            w = "comment written in ASCII for {}: '{}' as '{}'".format(self.name(), str(s).strip(), t.strip())
            if w not in self.warn:
                self.warn.append(w)
        return t

    # posts that cut a comment into fixed-width pieces anywhere, a word or a number too (round 9: "! WARNING: the
    # cutting ;" / "! 712.0 deg in total ( ;"): lithocam wraps the text at word boundaries into pieces of this width
    COMMENT_WIDTH = {"fanuc_r30ia": 20, "fanuc_rj3": 20}

    def comment(self, text):
        import textwrap
        name = str(getattr(self.info, "name", "") or "").lower()
        w = self.COMMENT_WIDTH.get(name)
        text = self.text(text)
        if w is None or len(text) <= w:
            self.robot.RunMessage(text, True)
            return
        for piece in textwrap.wrap(text, w, break_long_words=True, break_on_hyphens=False):
            self.robot.RunMessage(piece, True)

    def code(self, text, function_call=False):
        """Native code (or a routine call) through RunCode; _check_code later refuses the post if the post wrote it as
        a comment or not at all."""
        self.ident("code", text)
        self.robot.RunCode(text, function_call)
        self.codes.append((self.at, text))

    def pause(self, seconds: float):
        """A timed wait through Pause(ms). A post without Pause() refuses the record (claim C3: never dropped). A
        wait of 0 s cannot be said: Pause(0) is an operator stop in the RobotPost interface."""
        if seconds <= 0:
            raise RecordNotPosted(self.name(), self.at[0], self.at[1], "is a wait of {:g} s; a plug-in post's Pause(0) "
                                  "is an operator stop, so a zero wait cannot be posted. Give seconds > 0, or -1 for an "
                                  "operator stop".format(seconds))
        if not self.call("Pause", seconds * 1000.0):
            raise RecordNotPosted(self.name(), self.at[0], self.at[1], "is a wait of {:g} s, and the post has no "
                                                                       "Pause()".format(seconds))

    def stop(self, text):
        """An operator stop with its instruction: a comment, the message on the pendant, a program stop."""
        self.comment(text)
        self.robot.RunMessage(self.text(text)[:80], False)
        if self.info is not None and self.info.capabilities.get("stop_message"):
            return          # the message itself waits for the operator (a blocking popup); Pause(-1) would end it
        if self.info is not None and not self.info.capabilities.get("stop", True):
            # claim C3: a message-only stop lets the robot run on while the operator works in the cell; no machine
            # post. A simulation-only program (name ..._SIMONLY) keeps the warning
            if not self.sim:
                raise RecordNotPosted(self.info.name, self.at[0], self.at[1], "is an operator stop ('{}'), and the "
                                      "post has no program stop: it could only show a message while the robot "
                                      "runs on. Post with a post that stops, or post SIMULATION ONLY".format(
                                          _ascii(text)[:60]))
            self.warn.append("SIMULATION ONLY: {} has no program stop: '{}' is posted as a message only; the robot "
                             "does not wait for the operator".format(self.info.name, _ascii(text)))
        self.call("Pause", -1)

    def zone_of(self, r):
        z = -1.0 if r is None or float(r) <= 0 else float(r) * 1000.0
        if z != self.zone:
            self.call("setZoneData", z)
            self.zone = z

    def speed(self, v_mms=None, vj_frac=None):
        if v_mms and float(v_mms) != self.v:
            self.call("setSpeed", float(v_mms))
            self.v = float(v_mms)
        if vj_frac and float(vj_frac) != self.vj:
            self.call("setSpeedJoints", math.degrees(self.jmax * float(vj_frac)))
            self.vj = float(vj_frac)

    def ops(self, ops):
        native_line = {"urscript": _ur_ops, "krl": _krl_ops, "rapid": _rapid_ops}.get(self.native)
        for op in ops:
            k = op[0]
            if k in ("do", "wait_di"):
                method = "setDO" if k == "do" else "waitDI"
                if not (self.info is None or self.info.capabilities.get("io", True)) or \
                        not self.call(method, op[1], 1 if op[2] else 0):
                    raise ValueError("not posted: the I/O action {} {} needs a working {}() in this post. The "
                                     "program is refused".format(k, " ".join(map(str, op[1:])), method))
            elif k == "dwell":      # round 10: the cell I/O dwell through the same check (True, nan, inf posted)
                s = _seconds(op[1], self.name(), self.at[0], self.at[1])
                if s < 0:
                    raise RecordNotPosted(self.name(), self.at[0], self.at[1], "has a cell I/O dwell of {:g} s; a "
                                                                               "dwell is 0 s or longer".format(s))
                if s > 0:           # a 0 s dwell of the cell I/O is no wait (as the native writers' 0)
                    self.pause(s)
            elif k == "message":
                self.stop(op[1])
            elif k == "comment":
                self.comment(op[1])
            elif native_line is not None:      # analog outputs, registers, calls: the native statement as code
                for line in native_line([op]):
                    self.code(line.strip())
            else:              # claim C3: an I/O action is posted or the program is refused, never a comment
                raise ValueError("not posted: the I/O action {} {} has no equivalent in the post {}. The program is "
                                 "refused".format(k, " ".join(map(str, op[1:])),
                                                  self.info.name if self.info else "post"))


def _make_writable(root: Path) -> None:
    """Make a folder tree removable: a folder gets read, write and search (0o700), a file read and write. A folder must
    keep its search bit: with 0o600 a normal user on Linux cannot enter it, list it or remove what is inside (root can,
    which hid this in every run as root). Top-down: each folder is opened up before it is listed."""
    import stat
    stack = [root]
    while stack:
        d = stack.pop()
        try:
            _real_os.chmod(d, stat.S_IRWXU)
        except OSError:
            continue
        try:
            entries = list(_real_os.scandir(d))
        except OSError:
            continue
        for e in entries:
            try:
                if e.is_dir(follow_symlinks=False):
                    stack.append(Path(e.path))
                else:
                    _real_os.chmod(e.path, stat.S_IWRITE | stat.S_IREAD)
            except OSError:
                pass


def _remove_tree(path: Path) -> None:
    """Remove a post's sandbox folder. Windows refuses to delete a file that is still open, so the removal is retried
    (after a garbage collection, which closes handles of dropped objects); a folder that stays is a refusal."""
    import gc
    import shutil
    for k in range(10):
        if not _real_os.path.lexists(path):
            return
        _make_writable(path)                            # a read-only file is not deleted on Windows
        shutil.rmtree(path, ignore_errors=True)
        if not _real_os.path.lexists(path):
            return
        gc.collect()
        _real_time.sleep(0.05 * (k + 1))
    left = sorted(p.relative_to(path).as_posix() for p in path.rglob("*") if p.is_file())
    raise PostFailed("the plug-in post's sandbox folder {} could not be removed (files still open: {}); delete it by "
                     "hand. Nothing was posted".format(path, ", ".join(left) or "none"))


class _SandboxDir:
    """A sandbox folder lithocam owns for one post run: created with mkdtemp, and on exit (return or any exception)
    every file the post left open is closed and the folder removed (_remove_tree). Audit 2026-12-05: a post that
    failed with an open handle left its program files in %TEMP%/lithocam_post_*."""

    def __init__(self):
        self.path: Optional[Path] = None
        self.sandboxes: List["Sandbox"] = []

    def __enter__(self) -> "_SandboxDir":
        self.path = Path(tempfile.mkdtemp(prefix="lithocam_post_"))
        return self

    def __exit__(self, et, ev, tb):
        for sb in self.sandboxes:
            sb.close_all()
        self.sandboxes.clear()
        _remove_tree(self.path)
        return False


def run_post(info, recs: Sequence[Rec], **options) -> PostResult:
    """Post `recs` with the plug-in post `info` (_run_post). Any exception other than a refusal (ValueError,
    PostSandboxError) from the post, vendored or user, or from lithocam's driving of it, is a refusal PostFailed with
    the reason; the post's sandbox folder is removed in every case, so no program file is left anywhere."""
    try:
        return _run_post(info, recs, **options)
    except (ValueError, PostSandboxError):
        raise
    except (Exception, SystemExit) as e:
        raise PostFailed("not posted: the plug-in post {} failed ({}: {}); no program was written".format(
            getattr(info, "name", info), type(e).__name__, e)) from e


def _run_post(info, recs: Sequence[Rec], **options) -> PostResult:
    """Post `recs` (lithocam records: radians, metres, robot base frame) with the plug-in post `info`
    (a registry.PostInfo). Options: base_frame (4x4, the controller base in the planning base frame), blend_mm (mm
    in every family; the old `blend` is deprecated, lithocam.post.blend_mm), zone_mm, joint_speed_max (rad/s),
    joint_accel (rad/s2), linear_accel (m/s2), io (cell I/O for the post's native family), conf (callable q ->
    [rear, lower, flip]), robot_name, stamp (datetime for headers), warnings (a list to append to),
    calibration (URScript family: a UR controller calibration)."""
    recs = list(recs)
    if options.get("calibration") is not None:
        if info.native != "urscript":
            raise ValueError("calibration: a UR controller calibration applies to URScript posts only")
        from ..urcal import calibrated_records
        recs = calibrated_records(recs, options["calibration"])
    if not recs or recs[0].kind != "start":
        recs.insert(0, Rec("start", {"name": "lithocam"}))
    if recs[-1].kind != "end":
        recs.append(Rec("end"))
    warnings: List[str] = options.get("warnings") if isinstance(options.get("warnings"), list) else []
    from ..post import require_external_axes
    # the declared roles (start record axes, option axes) as the native writers read them; every motion carries its
    # planned E1 (and E2), never a written default
    require_external_axes(recs, options)
    e1 = _uses_e1(recs)
    n_ext = _n_ext(recs)
    if info.capabilities.get("needs_pulses") and options.get("pulses_per_deg") is None:
        raise ValueError("{} writes joint targets in encoder pulses: pass pulses_per_deg (one value per joint, from "
                         "the robot's parameters). lithocam does not assume a value".format(info.name))
    if e1 and not info.capabilities.get("external_axes"):
        raise ValueError("{} posts no external axes: these records drive the turntable as E1. Use a post with "
                         "external axes, or turn the table by the operator or a PLC".format(info.name))
    # a post that writes no comments cannot carry the payload lines (wiresaw fixes 10, finding 5): a program with a
    # tool record (its payload note), a payload or load diagram line or a SIMULATION ONLY banner is refused; also any
    # comment that is a warning, a PLACEHOLDER or names the payload (a plain "WARNING: payload not entered" comment
    # posted: wiresaw fixes 11)
    if info.name in COMMENTLESS_POSTS:
        must = ["tool {} payload".format(r.data.get("id", "")) for r in recs if r.kind == "tool"] + \
            (["payload not entered"] if payload_unverified(recs) else []) + load_header_lines(recs) + \
            [str(r.data.get("text", "")) for r in recs if r.kind == "comment" and
             any(w in str(r.data.get("text", "")).upper() for w in COMMENTLESS_MUST_CARRY)]
        # an operator stop and a table the operator turns are a comment, a message and a stop: all dropped by such a
        # post, so the robot would run on past them (wiresaw fixes 12)
        must += ["pause: {}".format(r.data.get("text") or "operator stop") for r in recs
                 if r.kind == "pause" and float(r.data.get("seconds", -1)) < 0]
        must += ["table to {} deg by the operator".format(r.data.get("deg", 0)) for r in recs
                 if r.kind == "table" and r.data.get("driven") not in ("e1", "io")]
        if must:
            raise ValueError("not posted: the plug-in post {} {}, so the program cannot carry its payload and safety "
                             "lines ({}). Use a post that writes comments".format(
                                 info.name, COMMENTLESS_POSTS[info.name], "; ".join(must)[:400]))
    # ruling D10 for the KRL and RAPID families: a payload not known (a tool record or the mounted load) is refused
    # unless allow_unknown_payload, as the native writers do (kuka_krc4 and abb_rapid_* posted it: wiresaw fixes 12)
    pu = payload_unverified(recs)
    if pu and info.native in ("krl", "rapid") and not options.get("allow_unknown_payload"):
        raise ValueError("not posted: {}. The {} plug-in post {} would run with it: enter the mass, or pass "
                         "allow_unknown_payload=True to post the PLACEHOLDER warning".format(
                             pu, info.native.upper(), info.name))

    # process records through the cell I/O of the post's native family
    io = options.get("io")
    if io is None:
        m = next((r for r in recs if r.kind == "io_map"), None)
        if m is not None and m.data.get("io") is not None:
            io = cell_io.from_dict(m.data["io"], str(m.data.get("path", "")))
    io = cell_io.coerce(io)
    note = None
    if io is not None and io.controller != info.native:
        note = "cell I/O '{}' is for {} programs, not the {} post: process records post as comments".format(
            io.name, io.controller, info.name)
        warnings.append(note)
        io = None
    given = next((r.data.get("name") for r in recs if r.kind == "start"), "lithocam") or "lithocam"
    if not str(given).isascii():         # round 7: never a silent rename of a program name
        raise ValueError("not posted: program name '{}' must be ASCII for {}".format(given, info.name))
    sim = str(given).endswith("_SIMONLY")
    if sim:     # round 9: a SIMULATION ONLY program carries its comment, whoever built the records
        from . import sim_warning
        if not any(r.kind == "comment" and r.data.get("text") == sim_warning(info.name) for r in recs):
            recs.insert(1, Rec("comment", {"text": sim_warning(info.name)}))

    # round 7, decision 2: the post runs in its own process (_isolated); the callables of the options (fk, conf)
    # are evaluated here, so the process gets data only
    recs = _resolved(recs, options)
    opts = {k: v for k, v in options.items() if k not in ("fk", "conf", "calibration", "warnings", "io", "timeout_s",
                                                          "blend", "blend_mm", "_sim_probe")}
    # the zone, here: the deprecation warning of `blend` reaches the caller (post.blend_mm)
    if opts.get("zone_mm") is None and (options.get("blend_mm") is not None or options.get("blend") is not None):
        from ..post import blend_mm
        opts["zone_mm"] = blend_mm(dict(options, warnings=warnings), info.native)
    # decision B: the exact bytes the child runs, read and (vendored) checked against the pins here
    src = {"post": _source(info.path, info.source == "vendor", info.name),
           "robodk": _source(VENDOR / "robodk.py", True, info.name)}
    # decision A: what lithocam gives the post, computed here with a stand-in for the post (no post code runs)
    want = _expected(info, recs, opts, io, note)
    limit = _page_limit(src["post"], opts)
    timeout = options.get("timeout_s")
    if timeout is None:
        timeout = POST_TIMEOUT_S
    elif isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not _finite(timeout) \
            or float(timeout) <= 0:     # round 10: -1, nan and inf reached Popen.communicate; round 11: 10 ** 400
        raise ValueError("not posted: timeout_s {} is not a time limit (a finite number of seconds above 0)".format(
            _short(timeout)))
    timeout = float(timeout)
    with _SandboxDir() as box:
        out = box.path / "out"
        out.mkdir()
        meta = _isolated(box.path, {"info": info, "recs": recs, "options": opts, "io": io, "note": note,
                                    "src": src}, timeout, info.name)
        _unexpected(box.path, info.name)
        files = _collect(out)
        if not files:
            raise ValueError("the plug-in post {} saved no file".format(info.name))
        _check_bytes(files, info.name, info.extension)
        _check_code(files, want["codes"], info.name)
        _same_report(meta, want, limit, info.name)
        folder = ""
        if sim and not options.get("_sim_probe"):
            from . import sim_folder_note, sim_warning
            lost = sim_lost(files)
            if lost:
                # owner decision 2026-12-06: folder mode only for a post that cannot keep the marks. Decided from its
                # own output: the same post, options and program name on the program's head (to its first motion). A
                # post that keeps the marks there dropped them here: refused, never folder mode
                if any(not sim_lost(p) for p in _probes(info, recs, options)):
                    raise ValueError("not posted (SIMULATION ONLY): the plug-in post {} keeps the SIMULATION ONLY "
                                     "marks on the head of this program but {} on the whole program; it is refused "
                                     "(folder mode is only for posts that cannot keep the marks)".format(
                                         info.name, lost))
                folder = lost
            if sim_warning(info.name) not in warnings:      # first, so no caller shows the program without it
                warnings.insert(0, sim_warning(info.name))
            if folder and sim_folder_note(info.name, folder) not in warnings:
                warnings.insert(1, sim_folder_note(info.name, folder))
        warnings.extend(want["warnings"])
        # display text only: the post's own notes (a missing setAcceleration, ...) that lithocam did not make itself
        warnings.extend(w for w in (str(x) for x in meta.get("warnings") or []) if w not in want["warnings"])
        main = _main_file(files, want["name"], info)
        return PostResult(info.name, files, main, warnings, [str(x) for x in meta.get("log") or []],
                          [str(x) for x in meta.get("blocked") or []], io_calls=list(want["io_calls"]),
                          page_limit=limit, sim_folder=folder)     # round 11: the source's limit only


# ================================================================ process isolation (round 7, decision 2)
POST_TIMEOUT_S = 600.0          # a post that runs longer is stopped and refused
SRC = str(Path(__file__).resolve().parents[2])          # the folder holding the lithocam package


def _resolved(recs: List[Rec], options: Dict) -> List[Rec]:
    """The records with the TCP pose (fk) and configuration flags (conf) of each move filled in, as the driver would
    ask for them; the plug-in post's process then needs no callable."""
    fk, conf = options.get("fk"), options.get("conf")
    if not callable(fk) and not callable(conf):
        return recs
    out = []
    for r in recs:
        d = r.data
        if r.kind in ("movej", "movel", "movec"):
            d = dict(d)
            if d.get("pose") is None and callable(fk):
                d["pose"] = fk(d["q"])
            if callable(conf):
                if d.get("conf") is None:
                    d["conf"] = list(conf(d["q"]))
                if r.kind == "movec" and d.get("q_via") is not None:
                    d["_conf_via"] = list(conf(d["q_via"]))
        out.append(Rec(r.kind, d))
    return out


def _collect(out: Path) -> Dict[str, bytes]:
    """The files in the post's output folder (relative path -> bytes); nothing else of its process is read."""
    return {p.relative_to(out).as_posix(): p.read_bytes() for p in sorted(out.rglob("*")) if p.is_file()}


# ================================================================ the parent's own checks (round 8, decisions A, B)
PINS = VENDOR / "SHA256SUMS"        # sha256sum format: "<hex>  <file name>", one line per vendored .py file


def _pins() -> Dict[str, str]:
    try:
        text = PINS.read_text(encoding="ascii")
    except OSError as e:
        raise PostFailed("not posted: the pin list of the vendored posts {} cannot be read ({}); no vendored post "
                         "runs without it".format(PINS, e)) from None
    return {ln.split()[1]: ln.split()[0].lower() for ln in text.splitlines() if len(ln.split()) == 2}


def _source(path: Path, vendored: bool, post: str) -> bytes:
    """The bytes of a post file (or robodk.py), read once here; the child compiles these bytes, never the file again.
    A vendored file must match its SHA-256 pin (decision B): a modified vendored post is refused with the reason."""
    import hashlib
    data = Path(path).read_bytes()
    if vendored:
        want = _pins().get(Path(path).name)
        got = hashlib.sha256(data).hexdigest()
        if want != got:
            raise PostFailed("not posted ({}): the vendored file {} is {} (SHA-256 {}, pinned {} in {}). Restore it "
                             "from the vendored commit, or copy it to a LITHOCAM_POSTS folder as your own post".format(
                                 post, Path(path).name, "not pinned" if want is None else "modified", got,
                                 want or "none", PINS.name))
    return data


class _Recorder:
    """A stand-in for the post in lithocam's own process (_expected): every call is accepted and writes nothing."""
    LOG = ""

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return lambda *a, **k: None


def _expected(info, recs: List[Rec], options: Dict, io, note) -> Dict:
    """What lithocam gives the post for these records, computed in the parent by driving a stand-in (_Recorder):
    the native code lines with their records (for _check_code), the I/O calls in order (for the read-back), the
    program name and lithocam's own warnings. A refusal of lithocam's own rules is raised here, before any post
    code runs. Nothing of this comes from the post's process (decision A)."""
    warnings: List[str] = []
    drv = _feed(info, recs, _Recorder(), types.SimpleNamespace(Mat=lambda rows: rows), options, io, note, warnings)
    return {"codes": list(drv.codes), "io_calls": list(drv.io_calls), "warnings": warnings,
            "name": _program_name(recs)}


def _page_limit(src: bytes, options: Dict) -> Optional[float]:
    """The post's own size limit (MAX_LINES_X_PROG) read from its source, not from its process: lithocam's own
    `post_kwargs` lines_x_prog, else the number assigned in the class RobotPost; None when not a plain number."""
    kw = options.get("post_kwargs") or {}
    odd = sorted(str(k) for k in kw if k != "lines_x_prog")
    if odd:     # round 10: no other post keyword reaches the post (a size limit could be lifted another way)
        raise ValueError("not posted: post_kwargs {} not supported; only lines_x_prog (at most the post's own "
                         "MAX_LINES_X_PROG)".format(", ".join(odd)))
    pinned = _source_limit(src)
    given = kw.get("lines_x_prog")
    if given is not None:       # round 9: a NaN, infinite, negative, fractional or bool limit refuses
        if _limit_value(given) is None:
            raise ValueError("not posted: post_kwargs lines_x_prog {!r} is not a size limit (a whole number of "
                             "lines, at least 1)".format(given))
        if pinned is None or float(given) > pinned:     # round 10: 1e300 lifted kuka_krc4's 1400
            raise ValueError("not posted: post_kwargs lines_x_prog {:g} exceeds the post's own size limit ({}); a "
                             "smaller limit only".format(float(given), "none stated" if pinned is None else
                                                         "MAX_LINES_X_PROG = {:g}".format(pinned)))
        return float(given)
    return pinned


def _source_limit(src: bytes) -> Optional[float]:
    """The size limit pinned in the post's source: the literal MAX_LINES_X_PROG of the class RobotPost; None when the
    source sets none. Round 10: any other assignment of MAX_LINES_X_PROG (computed, in a method, a second one)
    refuses, except the RoboDK keyword channel `if k == 'lines_x_prog': self.MAX_LINES_X_PROG = v` (post_kwargs,
    checked here against the literal)."""
    import ast
    try:
        with warnings.catch_warnings():       # upstream strings such as '\WObj' (SyntaxWarning)
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(src.decode("utf-8", errors="replace"))
    except (SyntaxError, ValueError):
        return None

    def flat(t):        # round 11: a tuple or list target (self.MAX_LINES_X_PROG, _ = 10 ** 9, 0)
        if isinstance(t, (ast.Tuple, ast.List)):
            for e in t.elts:
                yield from flat(e)
        elif isinstance(t, ast.Starred):
            yield from flat(t.value)
        else:
            yield t

    def sets_limit(t) -> bool:
        return any((isinstance(x, ast.Name) and x.id == "MAX_LINES_X_PROG") or
                   (isinstance(x, ast.Attribute) and x.attr == "MAX_LINES_X_PROG") for x in flat(t))

    def is_channel_test(t) -> bool:     # round 11: exactly `if k == 'lines_x_prog':` (not `if True or '...'`)
        return isinstance(t, ast.Compare) and isinstance(t.left, ast.Name) and len(t.ops) == 1 and \
            isinstance(t.ops[0], ast.Eq) and len(t.comparators) == 1 and \
            isinstance(t.comparators[0], ast.Constant) and t.comparators[0].value == "lines_x_prog"
    channel = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and is_channel_test(node.test):
            channel.update(id(st) for st in node.body)
    literal, others = [], []
    # round 11: the name as a string (setattr(self, 'MAX_LINES_X_PROG', ...), self.__dict__['MAX_LINES_X_PROG'])
    others += [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Constant) and n.value == "MAX_LINES_X_PROG"]
    for node in ast.walk(tree):
        targets = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(
            node, (ast.AugAssign, ast.AnnAssign)) else []
        if not any(sets_limit(t) for t in targets):
            continue
        if id(node) in channel and isinstance(node, ast.Assign) and isinstance(node.value, ast.Name) and \
                len(node.targets) == 1 and isinstance(node.targets[0], ast.Attribute):
            continue
        cls = next((c for c in tree.body if isinstance(c, ast.ClassDef) and c.name == "RobotPost"), None)
        if cls is not None and node in cls.body and isinstance(node, ast.Assign):
            try:
                literal.append(_limit_value(ast.literal_eval(node.value)))
                continue
            except ValueError:
                pass
        others.append(getattr(node, "lineno", 0))
    if others or len(literal) > 1 or (literal and literal[0] is None):
        raise ValueError("not posted: the post sets its size limit MAX_LINES_X_PROG in a way lithocam cannot read "
                         "(line {}); lithocam reads one literal whole number in the class RobotPost".format(
                             ", ".join(str(n) for n in others) or "of the class"))
    return literal[0] if literal else None


def _limit_of(meta: Dict) -> Optional[float]:
    """The size limit the post's process reported, compared with the source's (_same_report); never used (round 11:
    a limit set past the source reader, setattr or a tuple target, was taken from the report)."""
    v = meta.get("page_limit")
    return _limit_value(v)


def _limit_value(v) -> Optional[float]:
    """A size limit as a number of lines: a finite whole number of at least 1 (not a bool), else None. A NaN limit
    made every `longest > limit` False (round 9)."""
    try:                # round 11: 10 ** 400 raised a raw OverflowError
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
            return None
    except OverflowError:
        return None
    return float(v) if float(v) >= 1 and float(v) == int(v) else None


def _unexpected(root: Path, post: str) -> None:
    """The run's tree holds lithocam's request and the child's result, the empty work folder and the output folder
    with regular files only. Anything else (a file in work, beside the request, a link) refuses the post."""
    allowed = {root / "request.pkl", root / "result.json", root / "work", root / "out"}
    odd = []
    for p in sorted(root.rglob("*")):
        if p.is_symlink() or (p.exists() and not (p.is_file() or p.is_dir())):
            odd.append(p)
        elif p.parent == root and p not in allowed:
            odd.append(p)
        elif root / "work" in p.parents:
            odd.append(p)
    if odd:
        raise PostFailed("not posted: the plug-in post {} left files lithocam did not expect: {}; no program was "
                         "written".format(post, ", ".join(p.relative_to(root).as_posix() for p in odd)))


# Round 9: the kind of every file a plug-in post may save, by extension (the files the 65 vendored posts write, and
# their PROG_EXT). An extension that is not here, nor the post's own PROG_EXT, refuses the post: its bytes would go
# out unchecked. A program-number extension (.005 of the Nachi posts, .123 of OTC) is text.
GZIP_KINDS = {".urp"}                                  # the gzip program file of the Universal Robots posts
XML_KINDS = {".xml", ".dtx", ".pjx", ".pgx", ".ltx"}   # Staubli VAL3 and SRS files: XML, may start with a UTF-8 BOM
TEXT_KINDS = {".aubo", ".cnc", ".csv", ".dat", ".gpl", ".hrb", ".java", ".jbi", ".ls", ".mod", ".mpf", ".nc", ".pac",
              ".pcs", ".pdl", ".pg", ".pkt", ".prg", ".prl", ".py", ".script", ".src", ".tid", ".tip", ".txt", ".v2",
              ".vb1"}


def file_kind(path, own_ext: str = "") -> Optional[str]:
    """"gzip", "xml" or "text" for a file of a plug-in post by its extension; `own_ext` (the post's PROG_EXT) is
    text unless the table says otherwise. None: unknown, so not posted."""
    ext = Path(str(path)).suffix.lower()
    if ext in GZIP_KINDS:
        return "gzip"
    if ext in XML_KINDS:
        return "xml"
    if ext in TEXT_KINDS or re.fullmatch(r"\.\d{3}", ext, re.ASCII) or (own_ext and ext == "." + str(own_ext).lower()):
        return "text"           # round 10: ASCII digits only (.٠٠٥ was text)
    return None


def _xml_error(data: bytes) -> str:
    """"" when `data` (after an optional UTF-8 BOM) is one well-formed XML document, else why (round 10: plain KRL
    in a .pgx and an empty .urp payload passed)."""
    import xml.etree.ElementTree as ET
    body = data[3:] if data.startswith(b"\xef\xbb\xbf") else data
    if not body.strip():
        return "is empty"
    try:
        ET.fromstring(body)
    except ET.ParseError as e:
        return "is not well-formed XML ({})".format(e)
    return ""


def _payload(path, data: bytes) -> str:
    """The text of a plug-in file: the decompressed XML of a gzip .urp, else the bytes as ASCII."""
    if file_kind(path) == "gzip":
        try:
            data = _real_gzip.decompress(data)
        except (OSError, EOFError, ValueError):
            return ""
    return data.decode("ascii", errors="replace")


def check_file(path, data: bytes, post: str, own_ext: str = "") -> str:
    """"" when the bytes of a plug-in post's file suit its kind (file_kind), else the reason naming the file. Text:
    ASCII, no bare CR, no CR CR LF, one kind of line end (LF or CR LF; the controllers' rules are unknown:
    progwrite.BYTE_RULES). XML: the same after an optional UTF-8 byte order mark. gzip: a whole gzip stream."""
    from ..post import check_text_bytes
    name = Path(str(path)).name
    kind = file_kind(path, own_ext)
    if kind is None:
        return "{}: the extension '{}' is no known kind of plug-in program file, so its bytes cannot be checked".format(
            name, Path(str(path)).suffix)
    if kind == "gzip":
        try:
            if not data.startswith(b"\x1f\x8b"):
                raise OSError("no gzip header")
            inner = _real_gzip.decompress(data)
        except (OSError, EOFError, ValueError) as e:
            return "{}: is not a readable gzip file ({}), the kind its extension names".format(name, e)
        why = _xml_error(inner)         # round 10: the .urp payload is the program's XML
        return "{}: its gzip payload {}".format(name, why) if why else ""
    who = "the plug-in post " + post if post else "a plug-in post"
    why = check_text_bytes(name, data, who, ("\n", "\r\n"), xml_bom=(kind == "xml"))
    if why:
        return why
    bad = next((i for i, c in enumerate(data) if (c < 0x20 and c not in (0x09, 0x0A, 0x0D)) or c == 0x7F), None)
    if bad is not None:     # round 10: NUL, form feed and other control bytes; round 11: DEL
        return "{}: byte {} is the control character 0x{:02x}; {} needs printable text".format(name, bad, data[bad],
                                                                                              who)
    if kind == "xml":
        why = _xml_error(data)
        if why:
            return "{}: {}, the kind its extension names".format(name, why)
    return ""


def _check_bytes(files: Dict[str, bytes], post: str, own_ext: str = "") -> None:
    """Every file a plug-in post saved, by its kind (check_file); an unknown kind or a file that breaks its rule
    refuses the post."""
    for p, b in files.items():
        why = check_file(p, b, post, own_ext)
        if why:
            raise ValueError("not posted: " + why)


# Staubli VAL3 and SRS data and project files (XML, no code): they carry the name mark but need no comment
DATA_KINDS = {".dtx", ".pjx", ".ltx"}


def sim_lost(files: Dict[str, bytes]) -> str:
    """Round 9/10: "" when a SIMULATION ONLY program keeps its marks in its files: the NAME of every file (never a
    parent folder) carries _SIMONLY, and every program file (all but DATA_KINDS; a .urp inside its gzip XML) holds a
    SIMULATION ONLY line. Else how they are lost (fanuc_r30ia's fixture_SI.LS, Staubli start.pgx). Such files go out
    only in folder mode."""
    lost = [p for p in files if "_SIMONLY" not in Path(p).name.upper()]
    if lost:
        return "drops the _SIMONLY mark from {}".format(", ".join(lost))
    bare = [p for p, b in files.items() if Path(p).suffix.lower() not in DATA_KINDS
            and "SIMULATION ONLY" not in _payload(p, b).upper()]
    if bare:
        return "writes no SIMULATION ONLY comment in {}".format(", ".join(bare))
    if all(Path(p).suffix.lower() in DATA_KINDS for p in files):    # round 11: data files only, no line at all
        return "writes no program file with a SIMULATION ONLY line"
    # owner decision 2026-12-07: the alpha banner whole in every program file (post.carries_alpha: letters and digits,
    # an XML .urp unescaped); a post that cuts or drops it saves in folder mode, SIMULATION_ONLY.txt carrying it
    from ..post import carries_alpha
    cut = [p for p, b in files.items() if Path(p).suffix.lower() not in DATA_KINDS
           and not carries_alpha(_payload(p, b), header_only=False)]
    if cut:
        return "does not carry the alpha banner whole in {}".format(", ".join(cut))
    return ""


def _probes(info, recs: List[Rec], options: Dict) -> List[Dict[str, bytes]]:
    """The files the post writes for shorter heads of the same program, with the same options and program name:
    the records before the first motion (no motion), and up to the first motion when that is shorter than the
    program. Round 11: on a one-motion program the second head was the program itself, so a post that dropped the
    marks only there went to folder mode; the motionless head decides it. A head the post cannot post is skipped."""
    first = next((k for k, r in enumerate(recs) if r.kind in ("movej", "movel", "movec")), None)
    heads = []
    if first is not None:
        heads.append(list(recs[:first]) + [Rec("end")])
        if first + 1 < len(recs) - 1:
            heads.append(list(recs[:first + 1]) + [Rec("end")])
    out = []
    for head in heads:
        try:
            out.append(run_post(info, head, **dict(options, _sim_probe=True, warnings=[])).files)
        except (Exception, SystemExit):     # noqa: BLE001 - a head the post refuses tells nothing
            continue
    return out


def _same_report(meta: Dict, want: Dict, limit: Optional[float], post: str) -> None:
    """The child's report must say what the parent computed itself; any difference refuses (decision A). The
    parent's values are the ones used."""
    def norm(xs):
        return [tuple(x) if isinstance(x, (list, tuple)) else x for x in xs]
    got_codes = norm([[(int(c[0]), str(c[1])), str(c[2])] if isinstance(c, (list, tuple)) and len(c) == 3 else c
                      for c in meta.get("codes") or []])
    diffs = []
    if got_codes != [((int(a[0]), str(a[1])), str(c)) for a, c in want["codes"]]:
        diffs.append("code lines")
    if norm(meta.get("io_calls") or []) != norm([list(x) for x in want["io_calls"]]):
        diffs.append("I/O calls")
    if meta.get("name") != want["name"]:
        diffs.append("program name")
    child = meta.get("page_limit")
    if limit is not None:       # round 9: a report of no limit (None) where the source states one is a forge too
        if _limit_of(meta) != limit:
            diffs.append("size limit")
    elif child is not None:     # round 11: the source states none, so a reported limit was set past the reader
        diffs.append("size limit")
    if diffs:
        raise PostFailed("not posted: the plug-in post {}'s process reported other {} than lithocam gave it; no "
                         "program was written".format(post, ", ".join(diffs)))


def _child_env(work: Path) -> Dict[str, str]:
    """A minimal environment: the system root Windows needs, the temp folder inside the run's tree, and the path to
    lithocam. No user variables (keys, tokens, LITHOCAM_*) reach the post."""
    import sys
    env = {k: _real_os.environ[k] for k in ("SYSTEMROOT", "SystemRoot", "WINDIR") if k in _real_os.environ}
    env.update({"TEMP": str(work), "TMP": str(work), "TMPDIR": str(work), "PYTHONHASHSEED": "0",
                "PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1"})
    if not getattr(sys, "frozen", False):
        env["PYTHONPATH"] = SRC
    return env


def _isolated(root: Path, request: Dict, timeout: float, post: str) -> Dict:
    """Run the post in a new process: its own working and temp folder (root/work), a minimal environment, no
    inherited handles, stdin closed. The request goes in as a pickle lithocam wrote; the answer comes back as JSON
    (data only, never code). Raises the post's refusal, or PostFailed."""
    import json
    import pickle
    import sys
    work = root / "work"
    work.mkdir()
    (root / "request.pkl").write_bytes(pickle.dumps(request))
    cmd = [sys.executable, "-m", "lithocam.posts_compat.adapter", str(root)]
    if not getattr(sys, "frozen", False):
        cmd[1:1] = ["-B", "-s"]
    kw = dict(cwd=str(work), env=_child_env(work), stdin=_real_subprocess.DEVNULL, stdout=_real_subprocess.PIPE,
              stderr=_real_subprocess.PIPE, close_fds=True)
    if _real_os.name == "nt":
        kw["creationflags"] = getattr(_real_subprocess, "CREATE_NO_WINDOW", 0)
    p = _real_subprocess.Popen(cmd, **kw)
    try:
        _out, err = p.communicate(timeout=timeout)
    except _real_subprocess.TimeoutExpired:
        p.kill()
        p.communicate()
        raise PostFailed("not posted: the plug-in post {} did not finish in {:.0f} s and was stopped; no program "
                         "was written".format(post, timeout)) from None
    try:
        res = json.loads((root / "result.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        tail = err.decode("utf-8", errors="replace").strip().splitlines()[-3:]
        raise PostFailed("not posted: the plug-in post {} ended without a result (exit code {}{}); no program was "
                         "written".format(post, p.returncode, ": " + " | ".join(tail) if tail else "")) from None
    if not isinstance(res, dict):
        raise PostFailed("not posted: the plug-in post {} gave no readable result; no program was written".format(
            post))
    if res.get("ok"):
        # a report of success is not trusted (decision A): the caller checks the tree, the files and the code lines
        # itself; an exit code other than 0 beside it is a contradiction and refuses
        if p.returncode != 0:
            raise PostFailed("not posted: the plug-in post {} reported success but its process ended with exit code "
                             "{}; no program was written".format(post, p.returncode))
        return res
    raise _rebuilt(res)


def _rebuilt(res: Dict) -> BaseException:
    """The refusal the post's process raised, as the same kind of exception here."""
    msg = str(res.get("msg", ""))
    if res.get("kind") == "record":
        e = RecordNotPosted.__new__(RecordNotPosted)
        Exception.__init__(e, msg)
        e.writer, e.index, e.kind = res.get("writer"), res.get("index"), res.get("rec_kind")
        return e
    cls = {"failed": PostFailed, "sandbox": PostSandboxError, "value": ValueError}.get(res.get("kind"))
    if cls is not None:
        return cls(msg)
    return PostFailed("not posted: the plug-in post {} failed ({}: {}); no program was written".format(
        res.get("post"), res.get("type"), msg))


def _child_main(root: str) -> None:
    """The post's process: run the post (_drive) in the sandbox and write result.json beside the request."""
    import json
    import pickle
    rootp = Path(root)
    post = "post"
    try:
        req = pickle.loads((rootp / "request.pkl").read_bytes())
        post = getattr(req["info"], "name", post)
        res = dict(_drive(req["info"], req["recs"], rootp / "out", req["options"], req["io"], req["note"],
                          req.get("src") or {}), ok=True)
    except BaseException as e:      # noqa: BLE001 - every outcome goes back as data
        kind = ("record" if isinstance(e, RecordNotPosted) else "failed" if isinstance(e, PostFailed) else
                "sandbox" if isinstance(e, PostSandboxError) else "value" if isinstance(e, ValueError) else "other")
        res = {"ok": False, "kind": kind, "type": type(e).__name__, "msg": str(e), "post": post,
               "writer": getattr(e, "writer", None), "index": getattr(e, "index", None),
               "rec_kind": getattr(e, "kind", None)}
    (rootp / "result.json").write_text(json.dumps(res, default=str), encoding="utf-8")


def _program_name(recs: List[Rec]) -> str:
    return _safe_name(next((r.data.get("name") for r in recs if r.kind == "start"), "lithocam") or "lithocam")


def _drive(info, recs: List[Rec], out: Path, options: Dict, io, note, src: Optional[Dict] = None) -> Dict:
    """Drive the post with the records inside the sandbox (in the post's own process, _child_main). Returns the
    data of the run (warnings, log, blocked calls, I/O calls, the post's page limit, RunCode texts, program name):
    a report the parent compares with its own (_same_report), never trusts."""
    warnings: List[str] = []
    n_ext = _n_ext(recs)          # E1 and E2 (positioner fix 5), counted where the post runs (merge with paged posts)
    name = _program_name(recs)
    src = src or {}
    sb = Sandbox(out, options.get("stamp", DEFAULT_STAMP))
    try:
        rd = sb.load_robodk(src.get("robodk"))
        mod = sb.load(info.path, "lithocam_post_" + info.name, src.get("post"))
        for k in ROTVEC_FUNCTIONS:
            if callable(mod.__dict__.get(k)):
                mod.__dict__[k] = _robust_rotvec(mod.__dict__[k])
        n_axes = 6 + n_ext
        axes_type = ["R"] * 6 + ["J"] * n_ext
        kw = dict(options.get("post_kwargs") or {})
        if options.get("pulses_per_deg") is not None:            # Yaskawa INFORM: encoder pulses per degree
            kw["pulses_x_deg"] = list(options["pulses_per_deg"]) + [1.0] * (n_axes - len(options["pulses_per_deg"]))
        robot = mod.RobotPost(info.stem, options.get("robot_name", "lithocam robot"), n_axes, axes_type=axes_type,
                              **kw)
        page_limit = getattr(robot, "MAX_LINES_X_PROG", None)
        if options.get("_no_paging") and page_limit is not None:
            # the same post with its size limit lifted: posts_compat.post_program compares the two outputs to see
            # whether the post paged (or changed) the program at its limit
            robot.MAX_LINES_X_PROG = 10 ** 12
        drv = _feed(info, recs, robot, rd, options, io, note, warnings)
        robot.ProgSave(out.as_posix(), name, False, False)
        log = [ln for ln in sb.log if ln.strip()]
        if getattr(robot, "LOG", ""):
            log += [ln for ln in str(robot.LOG).splitlines() if ln.strip()]
        return {"warnings": [str(w) for w in warnings], "log": [str(x) for x in log],
                "blocked": [str(x) for x in sb.blocked], "codes": [list(at) + [c] for at, c in drv.codes],
                "io_calls": [[m, p, bool(v)] for m, p, v in drv.io_calls], "name": name,
                "page_limit": page_limit}
    finally:
        sb.close_all()          # the process ends next; every handle it held closes with it


def _feed(info, recs: List[Rec], robot, rd, options: Dict, io, note, warnings: List[str]) -> "_Driver":
    """Give the records to `robot` (the post in its process, or the parent's _Recorder) from ProgStart to
    ProgFinish. Returns the driver: the code lines and I/O calls it gave."""
    proc = cell_io.Process(io)
    name = _program_name(recs)
    opt = dict(options, _recs=recs)
    drv = _Driver(robot, rd, info, opt, warnings)
    blend = options.get("zone_mm")
    if blend is None and (options.get("blend_mm") is not None or options.get("blend") is not None):
        from ..post import blend_mm                       # mm in every dialect; `blend` is deprecated
        blend = blend_mm(dict(options, warnings=warnings), info.native)
    for ri, r in enumerate(recs):
        d = r.data
        k = r.kind
        drv.at = (ri, k)
        if k == "start":
            robot.ProgStart(name)
            drv.comment("posted by lithocam with the plug-in post {} ({}); validation: {}".format(
                info.name, info.file, info.validation))
            if info.validation != "parsed":
                drv.comment("generated only: check this program on the controller's simulator before use")
            if note:
                drv.comment(note)
            # a tool without a known payload (ruling D10): the header and the warnings say the controller's
            # payload setting is unverified, as the native URScript writer (wiresaw fixes 9, finding 6)
            pu = payload_unverified(recs)
            if pu:
                drv.comment("WARNING: " + pu)
                if "WARNING: " + pu not in warnings:
                    warnings.append("WARNING: " + pu)
            robot.setFrame(drv.mat(np.eye(4), base=False), -1, "lithocam base")
            if options.get("linear_accel"):
                drv.call("setAcceleration", float(options["linear_accel"]) * 1000.0)
            if options.get("joint_accel"):
                drv.call("setAccelerationJoints", math.degrees(float(options["joint_accel"])))
            # the zone lithocam's own writers use: exact stops unless a blend is asked for
            drv.zone = float(blend) if blend is not None and float(blend) > 0 else -1.0
            drv.call("setZoneData", drv.zone)
            if io is not None:
                drv.ops(io.start_ops())
        elif k == "end":
            for kk in proc.still_on():
                w = "WARNING: {} still on at the program end; turned off here".format(kk)
                warnings.append(w)
                drv.comment(w)
                drv.ops(proc.ops(kk, {"on": False, "rpm": 0}))
            robot.ProgFinish(name)
        elif k in PROCESS_KINDS:
            drv.ops(proc.ops(k, d))
        elif k == "dwell":
            s = _seconds(d.get("seconds", 0.0), info.name, ri, k)
            if s < 0:           # round 9: a negative dwell was dropped with readback PASS
                raise RecordNotPosted(info.name, ri, k, "is a dwell of {:g} s; a dwell is 0 s or longer".format(s))
            if s > 0:           # a 0 s dwell is no wait (the native writers' WAIT SEC 0)
                drv.pause(s)
        elif k == "comment":
            drv.comment(d.get("text", ""))
        elif k == "tool":
            tid = str(d.get("id", "tool"))
            robot.setTool(drv.mat(d["tcp"], base=False), _name_2_id(tid), tid)
            if payload(d)[0] is not None:             # the one mass check (a True or inf mass is no mass)
                drv.comment("tool {} mass {:.3f} kg: set the payload on the controller".format(
                    tid, payload(d)[0]))
            else:
                drv.comment("payload not set: enter the spindle and cutter mass before running")
        elif k == "speed":
            drv.speed(d.get("linear"), d.get("joint"))
        elif k in ("movej", "movel", "movec"):
            if d.get("r") is not None:
                drv.zone_of(d["r"])
            if d.get("pose") is None and callable(options.get("fk")):
                d = dict(d, pose=options["fk"](d["q"]))           # TCP pose of a joint target, base frame
            if k == "movel" and d.get("pose") is None:
                # claim C3: a joint move takes another path than the straight line asked for; never downgraded
                raise RecordNotPosted(info.name, ri, k, "is a linear move without a TCP pose; a joint move would "
                                                        "take another path. Give the record its pose or pass fk= "
                                                        "(joints in radians -> 4x4 pose in metres)")
            if k == "movej":
                drv.speed(None, d.get("vj"))
                pose = drv.mat(d["pose"]) if d.get("pose") is not None else None
                try:
                    robot.MoveJ(pose, drv.joints(d), drv.conf_of(d))
                except (TypeError, AttributeError) as e:
                    if pose is not None:
                        raise
                    raise ValueError("{} needs the TCP pose of every joint move: give the records a pose or "
                                     "pass fk= (joints in radians -> 4x4 pose in metres)".format(info.name)) from e
            elif k == "movel":
                drv.speed(d.get("v"), None)
                robot.MoveL(drv.mat(d["pose"]), drv.joints(d), drv.conf_of(d))
            else:   # movec: via point (q_via, pose_via) and end point (q, pose)
                if not info.capabilities.get("circular"):
                    raise ValueError("{} posts no circular moves".format(info.name))
                drv.speed(d.get("v"), None)
                via = {"q": d["q_via"], "e1": d.get("e1_via"), "e2": d.get("e2_via"),   # planned, checked above
                       "conf": d.get("_conf_via")}
                robot.MoveC(drv.mat(d["pose_via"]), drv.joints(via), drv.mat(d["pose"]), drv.joints(d),
                            drv.conf_of(via), drv.conf_of(d))
        elif k == "pause":
            s = _seconds(d.get("seconds", -1), info.name, ri, k)
            if s < 0:
                drv.stop(d.get("text") or "paused, press Continue")
            else:
                drv.pause(s)
        elif k in ("io_set", "io_wait"):
            method = "setDO" if k == "io_set" else "waitDI"
            if not info.capabilities.get("io", True) or not drv.call(method, d["port"],
                                                                     1 if d.get("value", True) else 0):
                raise RecordNotPosted(info.name, ri, k, "needs digital I/O, and the post has no working "
                                                        "{}()".format(method))
        elif k == "table" and d.get("driven") == "e1":
            drv.comment("turntable E1 to {:.3f} deg with the next motion".format(float(d.get("deg", 0.0))))
        elif k == "table" and d.get("driven") == "io":
            try:
                drv.ops(_table_ops(r, info.name, ri))
            except RecordNotPosted:
                raise
            except ValueError as e:
                raise RecordNotPosted(info.name, ri, k, "turns the table by I/O ({})".format(e)) from e
        elif k == "table":
            drv.stop("turn the table to {:.1f} deg, then continue".format(float(d.get("deg", 0.0))))
        elif k == "gripper":
            drv.code(_gripper_call(r, options, info.name, ri).strip())
        elif k == "call":       # a routine call is code: checked in the saved files like every code line
            if not str(d.get("name") or "").strip():
                raise RecordNotPosted(info.name, ri, k, "names no routine")
            drv.code(drv.ident("routine name", str(d["name"]).strip()), True)
        elif k == "io_map":
            pass
        elif k == "tool_length":   # claim C3: a safety check is posted or the program is refused
            raise RecordNotPosted(info.name, ri, k, "is a manual tool length check; a plug-in post has no "
                                                    "operator entry to compare the measured length: post it "
                                                    "with lithocam's own KRL, RAPID or URScript writer")
        else:
            raise RecordNotPosted(info.name, ri, k, "has no plug-in post mapping")
    return drv


def _seconds(v, post: str, index: int, kind: str) -> float:
    """The seconds of a pause or dwell: a finite real number (round 9: pause(nan) was written as WAIT SEC nan and
    dwell(nan) dropped, both with readback PASS). A bool, text, NaN or an infinity refuses the record. Checked in the
    parent (_expected) before any post code runs, whatever the shared prepare path checks."""
    if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)) or not _finite(v):
        raise RecordNotPosted(post, index, kind, "has seconds {}; a wait needs a finite number of seconds".format(
            _short(v)))
    s = float(v)
    if s > WAIT_MAX_S or not math.isfinite(s * 1000.0):     # round 10: 1e306 s became Pause(inf ms), WAIT SEC inf
        raise RecordNotPosted(post, index, kind, "waits {:g} s: a wait of more than {:g} s is refused ({})".format(
            s, WAIT_MAX_S, WAIT_MAX_RULE))
    return s


def _finite(v) -> bool:
    """A finite float (round 11: an int too big for a float, 10 ** 400, raised a raw OverflowError)."""
    try:
        return math.isfinite(float(v))
    except OverflowError:
        return False


def _short(v) -> str:
    """repr of a value, a long one cut (a 401-digit int in a message)."""
    r = repr(v)
    return r if len(r) <= 40 else r[:20] + "...({} characters)".format(len(r))


# the rule of dev/paged-posts (post.WAIT_MAX_S there; one constant at the merge)
WAIT_MAX_S = 16384.0
WAIT_MAX_RULE = ("no controller limit read; the largest time an IEEE 754 32-bit float holds to the posted 1 ms is "
                 "2^14 = 16384 s")


_COMMENT_MARKS = ("#", ";", "!", "//", "'", "(*", "REM ")


def _check_code(files: Dict[str, bytes], codes, post: str) -> None:
    """Claim C3: native code lithocam gave the post (a gripper statement, a cell I/O action) must stand in a saved
    file on a line where nothing before it starts a comment. Some posts write RunCode text as a comment (the
    Universal Robots post: '# code'); the post is then refused, naming the record."""
    lines = [ln for b in files.values() for ln in b.decode("utf-8", errors="replace").splitlines()]
    for (index, kind), code in codes:
        if not any(code in ln and not any(m in ln[:ln.index(code)] for m in _COMMENT_MARKS) for ln in lines):
            raise RecordNotPosted(post, index, kind, "needs the code '{}', and the post writes it only as a "
                                                     "comment".format(code))


def _main_file(files: Dict[str, bytes], name: str, info) -> str:
    ext = "." + info.extension.lower() if info.extension else ""
    names = list(files)
    for p in names:                        # the program named as asked, with the post's extension
        if Path(p).stem.lower() == name.lower() and (not ext or p.lower().endswith(ext)):
            return p
    for p in names:
        if ext and p.lower().endswith(ext):
            return p
    for p in names:
        if Path(p).stem.lower() == name.lower():
            return p
    return names[0]


if __name__ == "__main__":      # the plug-in post's own process (_isolated)
    import sys as _sys
    _child_main(_sys.argv[1])