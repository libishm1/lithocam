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
"""
from __future__ import annotations

import builtins
import datetime as _real_datetime
import gzip as _real_gzip
import io as _io
import math
import os as _real_os
import re
import subprocess as _real_subprocess
import tempfile
import time as _real_time
import types
import unicodedata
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
from ..post import PROCESS_KINDS, Rec, _krl_ops, _rapid_ops, _ur_ops

VENDOR = Path(__file__).resolve().parent / "vendor"
DEFAULT_STAMP = _real_datetime.datetime(2026, 1, 1, 0, 0, 0)   # the fixed clock the posts read (dates in headers)


class PostSandboxError(RuntimeError):
    """A plug-in post tried something the sandbox does not allow (dialog, network, write outside its folder)."""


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

    def text(self, path: Optional[str] = None) -> str:
        return self.files[path or self.main].decode("utf-8", errors="replace")

    def texts(self) -> List[str]:
        """Text of every file, main file first."""
        return [self.text()] + [self.text(p) for p in self.files if p != self.main]


# ================================================================ sandbox
_CODE: Dict[Path, tuple] = {}


def _code(path: Path):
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
            "webbrowser", "multiprocessing", "smtplib", "telnetlib", "asyncio", "shutil"}

    def __init__(self, outdir: Path, stamp: _real_datetime.datetime = DEFAULT_STAMP):
        self.outdir = Path(outdir).resolve()
        self.stamp = stamp
        self.log: List[str] = []
        self.blocked: List[str] = []
        self._uuid_n = 0
        self.modules: Dict[str, types.ModuleType] = {}
        self._build_stubs()
        self.builtins = dict(builtins.__dict__)
        self.builtins.update({"__import__": self._import, "open": self._open, "print": self._print,
                              "input": self._input, "exit": self._exit, "quit": self._exit})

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
        return builtins.open(file, mode, buffering, encoding, errors, newline, closefd, opener)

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
                  "spawnv", "spawnve", "fork", "putenv", "unsetenv", "chmod", "symlink", "link"):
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
        self.modules["os"] = o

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
            raw = _real_gzip.GzipFile(filename=_real_os.fspath(filename), mode=mode.replace("t", ""),
                                      compresslevel=compresslevel, mtime=0)
            if "t" in mode:
                return _io.TextIOWrapper(raw, encoding or "utf-8", errors, "\n" if newline is None else newline)
            return raw

        def gz_file(filename=None, mode=None, compresslevel=9, fileobj=None, mtime=None):
            if filename is not None and mode and any(c in mode for c in "wax+"):
                sb._inside(filename)
            return _real_gzip.GzipFile(filename, mode, compresslevel, fileobj, 0 if mtime is None else mtime)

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
    def load(self, path: Path, name: str) -> types.ModuleType:
        m = types.ModuleType(name)
        m.__file__ = str(path)
        m.__dict__["__builtins__"] = self.builtins
        exec(_code(path), m.__dict__)
        return m

    def load_robodk(self) -> types.ModuleType:
        rd = self.load(VENDOR / "robodk.py", "robodk")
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
    """Comment and message text in plain ASCII (controllers differ in their code pages)."""
    t = unicodedata.normalize("NFKD", str(s).replace("\n", " ").replace("\r", " "))
    return t.encode("ascii", "ignore").decode("ascii").replace('"', "'")


def _safe_name(name: str) -> str:
    n = re.sub(r"[^A-Za-z0-9_]", "_", str(name)) or "lithocam"
    return n if n[0].isalpha() else "P" + n


def _name_2_id(name: str) -> int:
    """The tool or frame number the way the posts expect it: the trailing number of the name, else -1."""
    words = str(name).split()
    return int(words[-1]) if words and words[-1].isdigit() else -1


def _uses_e1(recs) -> bool:
    return any(r.kind in ("movej", "movel", "movec") and r.data.get("e1") is not None for r in recs)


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
        self.e1 = _uses_e1(opt.get("_recs", []))
        self.conf = opt.get("conf")                                    # callable q (rad) -> conf flags, or None
        self.io_calls: List[tuple] = []

    # ------------------------------------------------------------ conversions
    def mat(self, T_m, base=True) -> object:
        T = np.asarray(T_m, dtype=float)
        if base:
            T = self.B_inv @ T
        rows = [[float(T[i, j]) * (1000.0 if j == 3 and i < 3 else 1.0) for j in range(4)] for i in range(4)]
        return self.rd.Mat(rows)

    def joints(self, d) -> List[float]:
        q = [math.degrees(float(v)) for v in d["q"]]
        if self.e1:
            q.append(float(d["e1"]) if d.get("e1") is not None else 0.0)
        return q

    def conf_of(self, d):
        if d.get("conf") is not None:
            return list(d["conf"])
        return list(self.conf(d["q"])) if callable(self.conf) else None

    # ------------------------------------------------------------ calls
    ALIASES = {"setSpeed": "Speed", "Pause": "Delay", "setAcceleration": "Acceleration"}   # older post interface

    def call(self, method: str, *args):
        f = getattr(self.robot, method, None) or getattr(self.robot, self.ALIASES.get(method, ""), None)
        if f is None:
            self.warn.append("{}: the post has no {}()".format(self.info.name if self.info else "post", method))
            return False
        f(*args)
        if method in ("setDO", "waitDI"):
            self.io_calls.append((method, args[0], bool(args[1])))
        return True

    def comment(self, text):
        self.robot.RunMessage(_ascii(text), True)

    def stop(self, text):
        """An operator stop with its instruction: a comment, the message on the pendant, a program stop."""
        self.comment(text)
        self.robot.RunMessage(_ascii(text)[:80], False)
        if self.info is not None and self.info.capabilities.get("stop_message"):
            return          # the message itself waits for the operator (a blocking popup); Pause(-1) would end it
        if self.info is not None and not self.info.capabilities.get("stop", True):
            self.warn.append("{} has no program stop: '{}' is posted as a message only; the robot does not "
                             "wait for the operator".format(self.info.name, _ascii(text)))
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
            if k == "do":
                self.call("setDO", op[1], 1 if op[2] else 0)
            elif k == "wait_di":
                self.call("waitDI", op[1], 1 if op[2] else 0)
            elif k == "dwell":
                if float(op[1]) > 0:
                    self.call("Pause", float(op[1]) * 1000.0)
            elif k == "message":
                self.stop(op[1])
            elif k == "comment":
                self.comment(op[1])
            elif native_line is not None:      # analog outputs, registers, calls: the native statement as code
                for line in native_line([op]):
                    self.robot.RunCode(line.strip(), False)
            else:
                self.comment("{} {}: not posted, map it for this controller".format(k, " ".join(map(str, op[1:]))))
                self.warn.append("cell I/O operation '{}' has no equivalent in this post: posted as a comment"
                                 .format(k))


def run_post(info, recs: Sequence[Rec], **options) -> PostResult:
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
    e1 = _uses_e1(recs)
    if info.capabilities.get("needs_pulses") and options.get("pulses_per_deg") is None:
        raise ValueError("{} writes joint targets in encoder pulses: pass pulses_per_deg (one value per joint, from "
                         "the robot's parameters). lithocam does not assume a value".format(info.name))
    if e1 and not info.capabilities.get("external_axes"):
        raise ValueError("{} posts no external axes: these records drive the turntable as E1. Use a post with "
                         "external axes, or turn the table by the operator or a PLC".format(info.name))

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
    proc = cell_io.Process(io)

    name = _safe_name(next((r.data.get("name") for r in recs if r.kind == "start"), "lithocam") or "lithocam")
    with tempfile.TemporaryDirectory(prefix="lithocam_post_") as tmp:
        out = Path(tmp) / "out"
        out.mkdir()
        sb = Sandbox(out, options.get("stamp", DEFAULT_STAMP))
        rd = sb.load_robodk()
        mod = sb.load(info.path, "lithocam_post_" + info.name)
        for k in ROTVEC_FUNCTIONS:
            if callable(mod.__dict__.get(k)):
                mod.__dict__[k] = _robust_rotvec(mod.__dict__[k])
        n_axes = 7 if e1 else 6
        axes_type = ["R"] * 6 + (["J"] if e1 else [])
        kw = dict(options.get("post_kwargs") or {})
        if options.get("pulses_per_deg") is not None:            # Yaskawa INFORM: encoder pulses per degree
            kw["pulses_x_deg"] = list(options["pulses_per_deg"]) + [1.0] * (n_axes - len(options["pulses_per_deg"]))
        robot = mod.RobotPost(info.stem, options.get("robot_name", "lithocam robot"), n_axes, axes_type=axes_type,
                              **kw)
        opt = dict(options, _recs=recs)
        drv = _Driver(robot, rd, info, opt, warnings)
        blend = options.get("zone_mm")
        if blend is None and (options.get("blend_mm") is not None or options.get("blend") is not None):
            from ..post import blend_mm                       # mm in every dialect; `blend` is deprecated
            blend = blend_mm(dict(options, warnings=warnings), info.native)

        for r in recs:
            d = r.data
            k = r.kind
            if k == "start":
                robot.ProgStart(name)
                drv.comment("posted by lithocam with the plug-in post {} ({}); validation: {}".format(
                    info.name, info.file, info.validation))
                if info.validation != "parsed":
                    drv.comment("generated only: check this program on the controller's simulator before use")
                if note:
                    drv.comment(note)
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
                if float(d.get("seconds", 0.0)) > 0:
                    drv.call("Pause", float(d["seconds"]) * 1000.0)
            elif k == "comment":
                drv.comment(d.get("text", ""))
            elif k == "tool":
                tid = str(d.get("id", "tool"))
                robot.setTool(drv.mat(d["tcp"], base=False), _name_2_id(tid), tid)
                if d.get("mass"):
                    drv.comment("tool {} mass {:.3f} kg: set the payload on the controller".format(
                        tid, float(d["mass"])))
                else:
                    drv.comment("payload not set: enter the spindle and cutter mass before running")
            elif k == "speed":
                drv.speed(d.get("linear"), d.get("joint"))
            elif k in ("movej", "movel", "movec"):
                if d.get("r") is not None:
                    drv.zone_of(d["r"])
                if d.get("pose") is None and callable(options.get("fk")):
                    d = dict(d, pose=options["fk"](d["q"]))           # TCP pose of a joint target, base frame
                if k == "movej" or d.get("pose") is None:
                    if k == "movel":
                        warnings.append("a linear move without a pose is posted as a joint move")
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
                    via = {"q": d["q_via"], "e1": d.get("e1_via", d.get("e1"))}
                    robot.MoveC(drv.mat(d["pose_via"]), drv.joints(via), drv.mat(d["pose"]), drv.joints(d),
                                drv.conf_of(via), drv.conf_of(d))
            elif k == "pause":
                s = float(d.get("seconds", -1))
                if s < 0:
                    drv.stop(d.get("text") or "paused, press Continue")
                elif s > 0:
                    drv.call("Pause", s * 1000.0)
            elif k == "io_set":
                drv.call("setDO", d["port"], 1 if d.get("value", True) else 0)
            elif k == "io_wait":
                drv.call("waitDI", d["port"], 1 if d.get("value", True) else 0)
            elif k == "table" and d.get("driven") == "e1":
                drv.comment("turntable E1 to {:.3f} deg with the next motion".format(float(d.get("deg", 0.0))))
            elif k == "table" and d.get("driven") == "io":
                drv.ops(d.get("ops") or [])
            elif k == "table":
                drv.stop("turn the table to {:.1f} deg, then continue".format(float(d.get("deg", 0.0))))
            elif k == "gripper":
                if options.get("gripper_call"):
                    robot.RunCode(options["gripper_call"].format(width=d.get("width", 0), force=d.get("force", 0))
                                  .strip(), False)
                else:
                    drv.comment("gripper width {} mm force {} N".format(d.get("width", 0), d.get("force", 0)))
            elif k == "call":
                robot.RunCode(str(d.get("name", "")), True)
            elif k == "io_map":
                pass
            else:
                warnings.append("record '{}' has no plug-in post mapping: posted as a comment".format(k))
                drv.comment("lithocam record {} not posted".format(k))

        robot.ProgSave(out.as_posix(), name, False, False)
        files = {p.relative_to(out).as_posix(): p.read_bytes() for p in sorted(out.rglob("*")) if p.is_file()}
        if not files:
            raise ValueError("the plug-in post {} saved no file".format(info.name))
        main = _main_file(files, name, info)
        log = [ln for ln in sb.log if ln.strip()]
        if getattr(robot, "LOG", ""):
            log += [ln for ln in str(robot.LOG).splitlines() if ln.strip()]
        return PostResult(info.name, files, main, warnings, log, list(sb.blocked), io_calls=list(drv.io_calls))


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
