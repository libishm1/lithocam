# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""GPU and SSD thermal guard (docs/GPU.md, policy D18): pause heavy work when the GPU or the SSD runs hot.

    python tools/gpu_guard.py status                       one reading, the disk-error check and the power-limit block
    python tools/gpu_guard.py watch [--interval 2] [--csv log.csv]
    python tools/gpu_guard.py run [--pause-at 80] [--resume-at 60] [--ssd-pause-at 78] [--ssd-resume-at 65]
                                  [--require-ssd] [--log samples.csv] -- python tools/bench_gpu.py --smoke
    python tools/gpu_guard.py run --pid 1234                guard a process that is already running

`run` starts the command (or attaches to --pid), polls nvidia-smi and the NVMe drive that holds the working
directory, SUSPENDS the process when the GPU reaches --pause-at or the SSD reaches --ssd-pause-at, and RESUMES it
once the GPU is at --resume-at or below AND the SSD is at --ssd-resume-at or below. Kernels already queued finish;
no new work is submitted while the process is suspended. The guard never kills anything and only touches the process
it started or the one --pid names. Every sample (both temperatures) goes to a CSV log. In Python code,
`Guard().check()` between work units does the same without suspending.

`run` refuses to start (exit 3) when the System log holds disk errors since boot (disk 51, 11; Ntfs 50, 140, 11;
stornvme 129, 11). This follows the D: NVMe fault of 2026-11-16 (docs/GPU.md).

SSD temperature: read from the NVMe SMART log (composite and sensors 1..8) through
IOCTL_STORAGE_QUERY_PROPERTY on a zero-access handle. That needs NO admin rights on this machine (checked
2026-11-16). If that route fails, the guard tries Get-StorageReliabilityCounter (needs an elevated shell). If both
fail it prints one warning and continues GPU-only, unless --require-ssd is set, which refuses to start (exit 4).

Linux and macOS (docs/PLATFORMS.md): suspend and resume use SIGSTOP and SIGCONT on the process tree (`ps`). On Linux
the SSD temperature comes from the kernel's NVMe hwmon files in /sys (no root needed; kernel 5.5 or newer, NVMe only;
WSL has none). Where that is missing, and always on macOS, the guard says "SSD temperature not available" with the
reason and continues GPU-only. The disk-error check reads the Windows System log only; elsewhere it reports "not
checked" and does not block. GPU temperatures need nvidia-smi on every system (none on macOS).

Reads only: nvidia-smi --query-gpu, the NVMe health log, the System event log. Changing the power limit needs an
elevated shell and is left to the user (docs/GPU.md lists the commands).
"""
from __future__ import annotations

import argparse
import csv
import datetime
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from typing import Dict, List, Optional

FIELDS = ["timestamp", "temperature.gpu", "power.draw", "power.limit", "enforced.power.limit", "clocks.sm",
          "clocks.max.sm", "pstate", "utilization.gpu", "memory.used", "clocks_event_reasons.active",
          "clocks_event_reasons.sw_power_cap", "clocks_event_reasons.sw_thermal_slowdown",
          "clocks_event_reasons.hw_slowdown", "clocks_event_reasons.hw_thermal_slowdown"]

PAUSE_AT = 80.0      # C: pause heavy GPU work at or above this (D18)
RESUME_AT = 60.0     # C: resume once cooled to this
SSD_PAUSE_AT = 78.0  # C: pause when the SSD reaches this (990 PRO warning limit 82 C)
SSD_RESUME_AT = 65.0  # C: resume once the SSD is at or below this
SSD_WARNING = "SSD temperature not readable without admin; run the guard from an elevated shell"

# System-log disk-error events by provider. The provider matters: Hyper-V-Hypervisor also logs id 129 and
# FilterManager logs id 11 at every boot, and neither is a disk error.
DISK_ERROR_EVENTS = {"disk": {51, 11}, "Ntfs": {50, 140, 11}, "stornvme": {129, 11}}


def _num(v: str):
    v = v.strip()
    for unit in (" W", " MHz", " MiB", " %"):
        if v.endswith(unit):
            v = v[: -len(unit)]
    try:
        return float(v)
    except ValueError:
        return v                                  # "[N/A]", "P8", hex reason masks, timestamps


def read(fields: Optional[List[str]] = None) -> Dict[str, object]:
    """One nvidia-smi reading of GPU 0 as a dict (numbers as floats, 'N/A' fields as strings). {} without
    nvidia-smi."""
    fields = fields or FIELDS
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return {}
    out = subprocess.run([exe, "--query-gpu=" + ",".join(fields), "--format=csv,noheader"], capture_output=True,
                         text=True, timeout=20).stdout.strip().splitlines()
    if not out:
        return {}
    vals = [v for v in out[0].split(",")]
    return {f: _num(v) for f, v in zip(fields, vals)}


def temperature() -> Optional[float]:
    t = read(["temperature.gpu"]).get("temperature.gpu")
    return t if isinstance(t, float) else None


def temperature_and_draw():
    """(GPU temperature in C, GPU draw in W) from one nvidia-smi call; None where not readable."""
    r = read(["temperature.gpu", "power.draw"])
    t, w = r.get("temperature.gpu"), r.get("power.draw")
    return (t if isinstance(t, float) else None), (w if isinstance(w, float) else None)


# ---------------------------------------------------------------- SSD temperature (no admin)
def parse_nvme_health(log: bytes) -> Dict[str, object]:
    """NVMe SMART / health log (page 0x02, 512 bytes) -> {'composite': C, 'sensors': [C...], 'max': C,
    'critical_warning': int, 'warning_min': minutes above the warning limit}. Temperatures are Kelvin in the log;
    a sensor that reads 0 is not implemented and is skipped."""
    if len(log) < 216:
        raise ValueError("NVMe health log too short: {} bytes".format(len(log)))
    k = struct.unpack_from("<H", log, 1)[0]
    composite = float(k - 273) if k else None
    sensors = []
    for i in range(8):
        v = struct.unpack_from("<H", log, 200 + 2 * i)[0]
        if v:
            sensors.append(float(v - 273))
    temps = ([composite] if composite is not None else []) + sensors
    return {"composite": composite, "sensors": sensors, "max": max(temps) if temps else None,
            "critical_warning": log[0], "warning_min": struct.unpack_from("<I", log, 192)[0]}


def _win_open(path: str):
    import ctypes
    from ctypes import wintypes
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateFileW.restype = wintypes.HANDLE
    k32.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID, wintypes.DWORD,
                                wintypes.DWORD, wintypes.HANDLE]
    k32.DeviceIoControl.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.LPVOID, wintypes.DWORD, wintypes.LPVOID,
                                    wintypes.DWORD, ctypes.POINTER(wintypes.DWORD), wintypes.LPVOID]
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    h = k32.CreateFileW(path, 0, 3, None, 3, 0, None)       # access 0: no admin needed
    bad = h is None or int(h) in (-1, 0xFFFFFFFFFFFFFFFF, 0xFFFFFFFF)
    return k32, (None if bad else h)


def _ioctl(k32, h, code: int, inbuf: bytes, outlen: int) -> Optional[bytes]:
    import ctypes
    from ctypes import wintypes
    out = ctypes.create_string_buffer(outlen)
    n = wintypes.DWORD()
    ok = k32.DeviceIoControl(h, code, inbuf, len(inbuf), out, outlen, ctypes.byref(n), None)
    return out.raw[:n.value] if ok else None


def physical_drive_of(path: str) -> Optional[int]:
    """PhysicalDrive number of the volume that holds `path` (Windows, no admin), else None."""
    if os.name != "nt":
        return None
    drive = os.path.splitdrive(os.path.abspath(path))[0]
    if not drive:
        return None
    k32, h = _win_open("\\\\.\\" + drive)
    if h is None:
        return None
    try:
        d = _ioctl(k32, h, 0x2D1080, b"", 12)                 # IOCTL_STORAGE_GET_DEVICE_NUMBER
    finally:
        k32.CloseHandle(h)
    if not d or len(d) < 12:
        return None
    return struct.unpack_from("<III", d, 0)[1]


def ssd_via_ioctl(drive: int) -> Optional[Dict[str, object]]:
    """NVMe health log of PhysicalDrive<drive> through StorageDeviceProtocolSpecificProperty. No admin needed."""
    if os.name != "nt":
        return None
    k32, h = _win_open("\\\\.\\PhysicalDrive{}".format(drive))
    if h is None:
        return None
    try:
        query = struct.pack("<II", 50, 0)                                    # StorageDeviceProtocolSpecificProperty
        query += struct.pack("<IIIIIIIIII", 3, 2, 2, 0, 40, 512, 0, 0, 0, 0)  # NVMe, log page 0x02, sub value 0
        d = _ioctl(k32, h, 0x2D1400, query, 48 + 512)                       # IOCTL_STORAGE_QUERY_PROPERTY
    finally:
        k32.CloseHandle(h)
    if not d or len(d) < 48 + 512:
        return None
    try:
        r = parse_nvme_health(d[48:48 + 512])
    except ValueError:
        return None
    return r if r["max"] is not None else None


def ssd_via_powershell(drive: int) -> Optional[Dict[str, object]]:
    """Get-StorageReliabilityCounter (needs an elevated shell; 'Access to a CIM resource was not available' else)."""
    ps = shutil.which("powershell") or shutil.which("pwsh")
    if ps is None:
        return None
    cmd = ("$c = Get-PhysicalDisk -DeviceNumber {} | Get-StorageReliabilityCounter -ErrorAction Stop; "
           "Write-Output $c.Temperature").format(drive)
    try:
        r = subprocess.run([ps, "-NoProfile", "-NonInteractive", "-Command", cmd], capture_output=True, text=True,
                           timeout=30)
        t = float(r.stdout.strip().splitlines()[-1])
    except Exception:
        return None
    return {"composite": t, "sensors": [], "max": t, "critical_warning": 0, "warning_min": 0}


def nvme_hwmon_of(path: str, sysfs: str = "/sys", dev: Optional[tuple] = None) -> Optional[str]:
    """Linux: the hwmon folder of the NVMe controller that holds `path` (read-only sysfs, no root), else None.
    `dev` = (major, minor) of the volume, injectable for tests; else os.stat(path).st_dev. Kernels 5.5+ register the
    hwmon under the controller (/sys/class/nvme/nvmeN/hwmonM) or under its PCI device (.../nvmeN/device/hwmonM)."""
    import glob
    try:
        if dev is None:
            st = os.stat(path).st_dev
            dev = (os.major(st), os.minor(st))
        node = os.path.realpath(os.path.join(sysfs, "dev", "block", "{}:{}".format(*dev)))
    except (OSError, AttributeError, ValueError):
        return None
    cur = node
    while cur and cur != os.path.dirname(cur):
        if re.fullmatch(r"nvme\d+", os.path.basename(cur)):
            for pat in ("hwmon*", os.path.join("device", "hwmon*"), os.path.join("device", "hwmon", "hwmon*")):
                for h in sorted(glob.glob(os.path.join(cur, pat))):
                    if os.path.isfile(os.path.join(h, "temp1_input")):
                        return h
            return None
        cur = os.path.dirname(cur)
    return None


def ssd_via_sysfs(hwmon: str) -> Optional[Dict[str, object]]:
    """Linux NVMe hwmon temperatures (millidegrees C) in the dict of parse_nvme_health. temp1 is the composite."""
    import glob
    temps = {}
    for f in glob.glob(os.path.join(hwmon, "temp*_input")):
        m = re.search(r"temp(\d+)_input$", f)
        try:
            with open(f) as fh:
                temps[int(m.group(1))] = float(fh.read().strip()) / 1000.0
        except (OSError, ValueError, AttributeError):
            continue
    if not temps:
        return None
    composite = temps.get(1)
    sensors = [temps[k] for k in sorted(temps) if k != 1]
    vals = ([composite] if composite is not None else []) + sensors
    return {"composite": composite, "sensors": sensors, "max": max(vals), "critical_warning": 0, "warning_min": 0}


def os_label() -> str:
    return {"win32": "Windows", "darwin": "macOS"}.get(sys.platform, "Linux" if sys.platform.startswith("linux")
                                                                 else sys.platform)


class SsdProbe:
    """Picks the first working route for the drive that holds `path`; read() then returns the same dict or None.
    Windows: IOCTL, then PowerShell. Linux: NVMe hwmon in /sys. macOS: none. When nothing works, `reason` says why
    (printed once by `run`; the guard continues GPU-only)."""

    def __init__(self, path: str = ".", sysfs: str = "/sys"):
        self.path = path
        self.route = None
        self._fn = None
        self.reason = None
        if os.name == "nt":
            self.drive = physical_drive_of(path)
            self.label = "PhysicalDrive{}".format(self.drive)
            if self.drive is not None:
                for name, fn in (("ioctl", ssd_via_ioctl), ("powershell", ssd_via_powershell)):
                    if fn(self.drive) is not None:
                        self.route, self._fn = name, fn
                        break
            if self._fn is None:
                self.reason = SSD_WARNING
            return
        if sys.platform.startswith("linux"):
            self.drive = nvme_hwmon_of(path, sysfs)
            self.label = str(self.drive)
            if self.drive is not None and ssd_via_sysfs(self.drive) is not None:
                self.route, self._fn = "sysfs", ssd_via_sysfs
            else:
                self.reason = ("SSD temperature not available on Linux: no NVMe hwmon sensor for {} in {} (needs an "
                               "NVMe drive and kernel 5.5+; WSL has none)".format(os.path.abspath(path), sysfs))
            return
        self.drive, self.label = None, "-"
        self.reason = ("SSD temperature not available on {}: no unprivileged NVMe temperature read is implemented "
                       "there".format(os_label()))

    @property
    def available(self) -> bool:
        return self._fn is not None

    def read(self) -> Optional[Dict[str, object]]:
        return self._fn(self.drive) if self._fn else None


def disk_error_check_available() -> bool:
    """The System-log disk-error check exists on Windows only; elsewhere disk_errors_since_boot returns [] unread."""
    return os.name == "nt"


def disk_errors_since_boot(xml_events: Optional[str] = None) -> List[str]:
    """Disk-error events in the System log since boot, as short strings. `xml_events` injects wevtutil XML for tests.
    Not Windows: [] without reading anything (see disk_error_check_available)."""
    if xml_events is None:
        if os.name != "nt":
            return []
        import ctypes
        up_ms = ctypes.windll.kernel32.GetTickCount64()
        # Boot time in UTC with one minute of slack; the XPath TimeCreated filter wants ISO 8601 in UTC.
        boot = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(milliseconds=int(up_ms) + 60000)
        ids = sorted({i for v in DISK_ERROR_EVENTS.values() for i in v})
        q = "*[System[({}) and TimeCreated[@SystemTime>='{}']]]".format(
            " or ".join("EventID={}".format(i) for i in ids), boot.strftime("%Y-%m-%dT%H:%M:%S.000Z"))
        try:
            r = subprocess.run(["wevtutil", "qe", "System", "/q:" + q, "/f:xml", "/c:500"], capture_output=True,
                               text=True, timeout=60)
        except Exception as e:                      # cannot read the log: do not claim it is clean
            return ["System log not readable: {}".format(e)]
        if r.returncode != 0:
            return ["System log not readable: {}".format(r.stderr.strip()[:200])]
        xml_events = r.stdout
    found = []
    for m in re.finditer(r"<Event[ >].*?</Event>", xml_events, re.S):
        ev = m.group(0)
        prov = re.search(r"<Provider Name=['\"]([^'\"]+)['\"]", ev)
        eid = re.search(r"<EventID[^>]*>(\d+)</EventID>", ev)
        when = re.search(r"<TimeCreated SystemTime=['\"]([^'\"]+)['\"]", ev)
        if not (prov and eid):
            continue
        if int(eid.group(1)) in DISK_ERROR_EVENTS.get(prov.group(1), ()):
            found.append("{} {} at {}".format(prov.group(1), eid.group(1), when.group(1) if when else "?"))
    return found


class PauseLogic:
    """Pure pause / resume decision with hysteresis. update(gpu_c, ssd_c) returns 'pause', 'resume' or None.
    A reading of None (not available) never causes a pause and never blocks a resume."""

    def __init__(self, pause_at: float = PAUSE_AT, resume_at: float = RESUME_AT, ssd_pause_at: float = SSD_PAUSE_AT,
                 ssd_resume_at: float = SSD_RESUME_AT, max_watts: Optional[float] = None,
                 resume_watts: Optional[float] = None):
        """max_watts (no default: the caller's number) adds a power fallback: pause when the GPU draws more, resume
        once the draw is at or below resume_watts (default max_watts). A suspended job draws idle power, so the
        effect is a duty cycle that holds the mean draw down without changing the driver's power limit."""
        self.pause_at, self.resume_at = pause_at, resume_at
        self.ssd_pause_at, self.ssd_resume_at = ssd_pause_at, ssd_resume_at
        self.max_watts = max_watts
        self.resume_watts = max_watts if resume_watts is None else resume_watts
        self.paused = False
        self.reason = ""

    def update(self, gpu_c: Optional[float], ssd_c: Optional[float], watts: Optional[float] = None) -> Optional[str]:
        if not self.paused:
            why = []
            if self.max_watts is not None and watts is not None and watts > self.max_watts:
                why.append("GPU draw {:.0f} W > {:.0f} W".format(watts, self.max_watts))
            if gpu_c is not None and gpu_c >= self.pause_at:
                why.append("GPU {:.0f} C >= {:.0f} C".format(gpu_c, self.pause_at))
            if ssd_c is not None and ssd_c >= self.ssd_pause_at:
                why.append("SSD {:.0f} C >= {:.0f} C".format(ssd_c, self.ssd_pause_at))
            if why:
                self.paused, self.reason = True, " and ".join(why)
                return "pause"
            return None
        gpu_ok = gpu_c is None or gpu_c <= self.resume_at
        ssd_ok = ssd_c is None or ssd_c <= self.ssd_resume_at
        w_ok = self.max_watts is None or watts is None or watts <= self.resume_watts
        if gpu_ok and ssd_ok and w_ok:
            self.paused, self.reason = False, ""
            return "resume"
        return None


class Guard:
    """Blocks in check() while the GPU or the SSD is hot, until both have cooled to their resume levels.
    gpu_reader and ssd_reader return a temperature in C or None; sleep is injectable for tests."""

    def __init__(self, pause_at: float = PAUSE_AT, resume_at: float = RESUME_AT, poll_s: float = 2.0, log=print,
                 ssd_pause_at: float = SSD_PAUSE_AT, ssd_resume_at: float = SSD_RESUME_AT, ssd_reader=None,
                 gpu_reader=None, sleep=time.sleep):
        self.pause_at, self.resume_at, self.poll_s, self.log = pause_at, resume_at, poll_s, log
        self.logic = PauseLogic(pause_at, resume_at, ssd_pause_at, ssd_resume_at)
        self.ssd_reader, self.gpu_reader, self.sleep = ssd_reader, gpu_reader or temperature, sleep
        self.max_seen = float("-inf")
        self.max_ssd = float("-inf")
        self.paused_s = 0.0

    def _read(self):
        g = self.gpu_reader()
        s = self.ssd_reader() if self.ssd_reader else None
        if g is not None:
            self.max_seen = max(self.max_seen, g)
        if s is not None:
            self.max_ssd = max(self.max_ssd, s)
        return g, s

    def check(self) -> float:
        """Seconds spent waiting (0 when neither device is at its pause level)."""
        g, s = self._read()
        if self.logic.update(g, s) != "pause":
            return 0.0
        t0 = time.perf_counter()
        self.log("gpu_guard: {}, pausing until GPU <= {:.0f} C and SSD <= {:.0f} C".format(
            self.logic.reason, self.resume_at, self.logic.ssd_resume_at))
        while self.logic.paused:
            self.sleep(self.poll_s)
            g, s = self._read()
            self.logic.update(g, s)
        waited = time.perf_counter() - t0
        self.paused_s += waited
        self.log("gpu_guard: GPU {} C, SSD {} C, resuming after {:.0f} s".format(g, s, waited))
        return waited


# ---------------------------------------------------------------- suspend / resume a process
def _suspend_one(pid: int, on: bool) -> None:
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes
        ntdll = ctypes.WinDLL("ntdll")
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.OpenProcess.restype = wintypes.HANDLE
        k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        k32.CloseHandle.argtypes = [wintypes.HANDLE]
        fn = ntdll.NtSuspendProcess if on else ntdll.NtResumeProcess
        fn.argtypes = [wintypes.HANDLE]
        h = k32.OpenProcess(0x0800, False, pid)          # PROCESS_SUSPEND_RESUME
        if not h:
            raise OSError("cannot open process {} ({})".format(pid, ctypes.get_last_error()))
        try:
            fn(h)
        finally:
            k32.CloseHandle(h)
    else:
        import signal
        os.kill(pid, signal.SIGSTOP if on else signal.SIGCONT)


def _descendants(pid: int) -> List[int]:
    """Every live descendant of pid, parents before children. A venv python on Windows is a launcher whose child is
    the interpreter, so suspending the started PID alone would leave the work running."""
    pairs: List[tuple] = []
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        class PE(ctypes.Structure):
            _fields_ = [("dwSize", wintypes.DWORD), ("cntUsage", wintypes.DWORD), ("th32ProcessID", wintypes.DWORD),
                        ("th32DefaultHeapID", ctypes.c_size_t), ("th32ModuleID", wintypes.DWORD),
                        ("cntThreads", wintypes.DWORD), ("th32ParentProcessID", wintypes.DWORD),
                        ("pcPriClassBase", wintypes.LONG), ("dwFlags", wintypes.DWORD),
                        ("szExeFile", ctypes.c_char * 260)]
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
        k32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
        k32.Process32First.argtypes = [wintypes.HANDLE, ctypes.POINTER(PE)]
        k32.Process32Next.argtypes = [wintypes.HANDLE, ctypes.POINTER(PE)]
        k32.CloseHandle.argtypes = [wintypes.HANDLE]
        h = k32.CreateToolhelp32Snapshot(0x2, 0)          # TH32CS_SNAPPROCESS
        if not h or h == wintypes.HANDLE(-1).value:
            return []
        try:
            e = PE()
            e.dwSize = ctypes.sizeof(PE)
            ok = k32.Process32First(h, ctypes.byref(e))
            while ok:
                pairs.append((int(e.th32ProcessID), int(e.th32ParentProcessID)))
                ok = k32.Process32Next(h, ctypes.byref(e))
        finally:
            k32.CloseHandle(h)
    else:
        out = subprocess.run(["ps", "-e", "-o", "pid=,ppid="], capture_output=True, text=True).stdout
        for line in out.splitlines():
            f = line.split()
            if len(f) == 2 and f[0].isdigit() and f[1].isdigit():
                pairs.append((int(f[0]), int(f[1])))
    kids: Dict[int, List[int]] = {}
    for c, par in pairs:
        if c != par:
            kids.setdefault(par, []).append(c)
    found, queue, seen = [], [pid], {pid, os.getpid()}
    while queue:
        for c in kids.get(queue.pop(0), []):
            if c not in seen:
                seen.add(c)
                found.append(c)
                queue.append(c)
    return found


def _suspend(pid: int, on: bool) -> None:
    """Suspends or resumes pid and all of its descendants. Suspend goes parents first and looks twice, so a child
    started in between is caught; resume goes children first. A process that has ended is skipped."""
    if on:
        _suspend_one(pid, True)
        done = set()
        for _ in range(2):
            for c in _descendants(pid):
                if c not in done:
                    done.add(c)
                    try:
                        _suspend_one(c, True)
                    except OSError:
                        pass
    else:
        for c in reversed(_descendants(pid)):
            try:
                _suspend_one(c, False)
            except OSError:
                pass
        _suspend_one(pid, False)


def _alive(pid: int, proc) -> bool:
    if proc is not None:
        return proc.poll() is None
    if os.name == "nt":
        out = subprocess.run(["tasklist", "/FI", "PID eq {}".format(pid), "/NH"], capture_output=True, text=True)
        return str(pid) in out.stdout
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _fmt(v) -> str:
    return "n/a" if v is None else "{:.0f}".format(v)


def run(cmd: List[str], pid: Optional[int], pause_at: float, resume_at: float, poll_s: float,
        ssd_pause_at: float = SSD_PAUSE_AT, ssd_resume_at: float = SSD_RESUME_AT, ssd=None,
        log_path: Optional[str] = None, print_every: int = 10, max_watts: Optional[float] = None,
        resume_watts: Optional[float] = None) -> int:
    """`ssd` is an object with .read() returning the dict of parse_nvme_health, or None for GPU-only."""
    proc = subprocess.Popen(cmd) if cmd else None
    pid = proc.pid if proc is not None else pid
    logic = PauseLogic(pause_at, resume_at, ssd_pause_at, ssd_resume_at, max_watts, resume_watts)
    f = open(log_path, "a", newline="") if log_path else None
    wr = csv.writer(f) if f else None
    if wr and f.tell() == 0:
        wr.writerow(["time", "gpu_c", "ssd_max_c", "ssd_composite_c", "ssd_sensors_c", "state"])
    max_t = max_s = None
    n = 0
    try:
        while _alive(pid, proc):
            t, watts = temperature_and_draw() if max_watts is not None else (temperature(), None)
            sd = ssd.read() if ssd is not None else None
            st = sd["max"] if sd else None
            if t is not None:
                max_t = t if max_t is None else max(max_t, t)
            if st is not None:
                max_s = st if max_s is None else max(max_s, st)
            act = logic.update(t, st, watts)
            if act == "pause":
                _suspend(pid, True)
                print("gpu_guard: {}, suspended pid {}".format(logic.reason, pid), flush=True)
            elif act == "resume":
                _suspend(pid, False)
                print("gpu_guard: GPU {} C, SSD {} C, resumed pid {}".format(_fmt(t), _fmt(st), pid), flush=True)
            state = "paused" if logic.paused else "running"
            if wr:
                wr.writerow([datetime.datetime.now().isoformat(timespec="seconds"), _fmt(t), _fmt(st),
                             _fmt(sd["composite"]) if sd else "n/a",
                             "/".join(_fmt(x) for x in sd["sensors"]) if sd else "n/a", state])
                f.flush()
            if n % print_every == 0:
                print("gpu_guard: GPU {} C, SSD {} C, {}".format(_fmt(t), _fmt(st), state), flush=True)
            n += 1
            time.sleep(poll_s)
    finally:
        if logic.paused:
            _suspend(pid, False)
        if f:
            f.close()
    print("gpu_guard: done, max GPU {} C, max SSD {} C".format(_fmt(max_t), _fmt(max_s)), flush=True)
    return proc.returncode if proc is not None else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    sub.add_parser("status")
    w = sub.add_parser("watch")
    w.add_argument("--interval", type=float, default=2.0)
    w.add_argument("--csv")
    r = sub.add_parser("run")
    r.add_argument("--pause-at", type=float, default=PAUSE_AT)
    r.add_argument("--resume-at", type=float, default=RESUME_AT)
    r.add_argument("--poll", type=float, default=2.0)
    r.add_argument("--ssd-pause-at", type=float, default=SSD_PAUSE_AT)
    r.add_argument("--ssd-resume-at", type=float, default=SSD_RESUME_AT)
    r.add_argument("--max-watts", type=float, help="power fallback: pause while the GPU draws more than this "
                                                   "(no default; off when not given)")
    r.add_argument("--resume-watts", type=float, help="resume at or below this draw (default: --max-watts)")
    r.add_argument("--require-ssd", action="store_true", help="refuse to start without an SSD temperature reading")
    r.add_argument("--ssd-path", default=".", help="a path on the drive to watch (default: the working directory)")
    r.add_argument("--log", help="CSV of every sample (default: a file in the user temp folder)")
    r.add_argument("--pid", type=int)
    r.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args(argv)
    if a.mode == "status":
        for k, v in read().items():
            print("{:28s} {}".format(k, v))
        if shutil.which("nvidia-smi") is None:
            print("{:28s} {}".format("gpu", "not available (nvidia-smi not found)"))
        probe = SsdProbe(".")
        sd = probe.read()
        print("{:28s} {}".format("ssd.drive", probe.drive))
        print("{:28s} {}".format("ssd.route", probe.route))
        if sd:
            print("{:28s} {}".format("ssd.composite_c", sd["composite"]))
            print("{:28s} {}".format("ssd.sensors_c", sd["sensors"]))
        elif getattr(probe, "reason", None):
            print("{:28s} {}".format("ssd", probe.reason))
        if disk_error_check_available():
            errs = disk_errors_since_boot()
            print("{:28s} {}".format("disk errors since boot", len(errs)))
            for e in errs[:5]:
                print("  " + e)
        else:
            print("{:28s} {}".format("disk errors since boot", "not checked on " + os_label()))
        exe = shutil.which("nvidia-smi")
        if exe:
            print(subprocess.run([exe, "-q", "-d", "POWER"], capture_output=True, text=True).stdout)
        return 0
    if a.mode == "watch":
        f = open(a.csv, "a", newline="") if a.csv else None
        wr = csv.writer(f) if f else None
        if wr and f.tell() == 0:
            wr.writerow(FIELDS)
        try:
            while True:
                d = read()
                print(", ".join(str(d.get(k, "")) for k in FIELDS), flush=True)
                if wr:
                    wr.writerow([d.get(k, "") for k in FIELDS])
                    f.flush()
                time.sleep(a.interval)
        except KeyboardInterrupt:
            return 0
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
    if not cmd and a.pid is None:
        ap.error("run needs a command after -- or --pid")
    errs = disk_errors_since_boot()
    if errs:
        print("gpu_guard: refusing to start, the System log has {} disk error(s) since boot, first: {}".format(
            len(errs), errs[0]), file=sys.stderr, flush=True)
        return 3
    probe = SsdProbe(a.ssd_path)
    ssd = probe if probe.available else None
    if ssd is None:
        why = getattr(probe, "reason", None) or SSD_WARNING
        if a.require_ssd:
            print("gpu_guard: --require-ssd is set and the SSD temperature is not readable. " + why,
                  file=sys.stderr, flush=True)
            return 4
        print("gpu_guard: " + why, flush=True)
    else:
        print("gpu_guard: SSD temperature from {} via {}".format(getattr(probe, "label", probe.drive), probe.route),
              flush=True)
    if not disk_error_check_available():
        print("gpu_guard: disk errors since boot not checked on " + os_label(), flush=True)
    log_path = a.log or os.path.join(tempfile.gettempdir(), "gpu_guard_{}.csv".format(
        datetime.datetime.now().strftime("%Y%m%d_%H%M%S")))
    print("gpu_guard: sample log {}".format(log_path), flush=True)
    return run(cmd, a.pid, a.pause_at, a.resume_at, a.poll, a.ssd_pause_at, a.ssd_resume_at, ssd, log_path,
               max_watts=a.max_watts, resume_watts=a.resume_watts)


if __name__ == "__main__":
    sys.exit(main())
