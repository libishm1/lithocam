# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Memory and process facts without third-party packages: available physical memory, a process's working set and
private bytes, whether a process is alive. Windows through kernel32 (ctypes), elsewhere through /proc and sysconf."""
from __future__ import annotations

import os
import sys
from typing import Optional

_WIN = sys.platform == "win32"

if _WIN:
    import ctypes
    from ctypes import wintypes

    class _MEMSTATUS(ctypes.Structure):
        _fields_ = [("dwLength", wintypes.DWORD), ("dwMemoryLoad", wintypes.DWORD),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

    class _PMC(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]

    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _k32.OpenProcess.restype = wintypes.HANDLE
    _k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    _k32.CloseHandle.argtypes = [wintypes.HANDLE]
    _k32.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PMC), wintypes.DWORD]
    _k32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    _QUERY = 0x1000           # PROCESS_QUERY_LIMITED_INFORMATION
    _VM_READ = 0x0010
    _STILL_ACTIVE = 259


def total_mb() -> float:
    if _WIN:
        m = _MEMSTATUS()
        m.dwLength = ctypes.sizeof(m)
        _k32.GlobalMemoryStatusEx(ctypes.byref(m))
        return m.ullTotalPhys / 2 ** 20
    try:
        return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 2 ** 20
    except (ValueError, OSError):                  # a POSIX system without these names: macOS sysctl
        import subprocess
        out = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout
        return int(out.strip()) / 2 ** 20


def parse_vm_stat(text: str) -> Optional[float]:
    """macOS `vm_stat` output -> available MB (free + inactive + speculative pages, the pages the system hands out
    without paging), or None when the text has no page size or no counts."""
    import re
    m = re.search(r"page size of (\d+) bytes", text)
    if not m:
        return None
    pages = 0
    found = False
    for key in ("Pages free", "Pages inactive", "Pages speculative"):
        k = re.search(r"^{}:\s+(\d+)\.?\s*$".format(key), text, re.M)
        if k:
            pages += int(k.group(1))
            found = True
    return pages * int(m.group(1)) / 2 ** 20 if found else None


def available_mb() -> float:
    """Physical memory available now (MB)."""
    if _WIN:
        m = _MEMSTATUS()
        m.dwLength = ctypes.sizeof(m)
        _k32.GlobalMemoryStatusEx(ctypes.byref(m))
        return m.ullAvailPhys / 2 ** 20
    try:
        with open("/proc/meminfo") as f:
            for ln in f:
                if ln.startswith("MemAvailable:"):
                    return int(ln.split()[1]) / 1024
    except OSError:
        pass
    if sys.platform == "darwin":                   # no /proc and no SC_AVPHYS_PAGES on macOS
        import subprocess
        try:
            mb = parse_vm_stat(subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=10).stdout)
        except (OSError, subprocess.SubprocessError):
            mb = None
        if mb is not None:
            return mb
    try:
        return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 2 ** 20
    except (ValueError, OSError):                  # unknown: assume half of the memory is free (the pool's cap)
        return total_mb() / 2


def process_mb(pid: int) -> dict:
    """{"rss_mb": working set, "peak_mb": peak working set, "private_mb": private bytes} of a process; {} when it
    cannot be read."""
    if _WIN:
        h = _k32.OpenProcess(_QUERY | _VM_READ, False, int(pid)) or _k32.OpenProcess(_QUERY, False, int(pid))
        if not h:
            return {}
        try:
            c = _PMC()
            c.cb = ctypes.sizeof(c)
            if not _k32.K32GetProcessMemoryInfo(h, ctypes.byref(c), c.cb):
                return {}
            return {"rss_mb": c.WorkingSetSize / 2 ** 20, "peak_mb": c.PeakWorkingSetSize / 2 ** 20,
                    "private_mb": c.PagefileUsage / 2 ** 20}
        finally:
            _k32.CloseHandle(h)
    try:
        with open("/proc/{}/status".format(int(pid))) as f:
            d = {}
            for ln in f:
                k, _, v = ln.partition(":")
                if k in ("VmRSS", "VmHWM", "RssAnon"):
                    d[k] = int(v.split()[0]) / 1024
        return {"rss_mb": d.get("VmRSS", 0.0), "peak_mb": d.get("VmHWM", 0.0), "private_mb": d.get("RssAnon", 0.0)}
    except OSError:
        return {}


def physical_cores() -> Optional[int]:
    """Physical processor cores of this machine, or None when they cannot be read (then callers use the logical
    count and say so). Windows: GetLogicalProcessorInformation, RelationProcessorCore entries (the processor group
    of this process, up to 64 logical processors). Linux: distinct (package, core) pairs in /sys."""
    if _WIN:
        try:
            class _SLPI(ctypes.Structure):
                _fields_ = [("mask", ctypes.c_size_t), ("rel", ctypes.c_int), ("data", ctypes.c_ulonglong * 2)]
            n = wintypes.DWORD(0)
            _k32.GetLogicalProcessorInformation(None, ctypes.byref(n))
            count = n.value // ctypes.sizeof(_SLPI)
            if not count:
                return None
            buf = (_SLPI * count)()
            if not _k32.GetLogicalProcessorInformation(buf, ctypes.byref(n)):
                return None
            cores = sum(1 for e in buf[:n.value // ctypes.sizeof(_SLPI)] if e.rel == 0)   # RelationProcessorCore
            return cores or None
        except (OSError, AttributeError, ValueError):
            return None
    try:
        import glob
        pairs = set()
        for d in glob.glob("/sys/devices/system/cpu/cpu[0-9]*/topology"):
            with open(d + "/physical_package_id") as f:
                pkg = f.read().strip()
            with open(d + "/core_id") as f:
                core = f.read().strip()
            pairs.add((pkg, core))
        return len(pairs) or None
    except OSError:
        return None


def alive(pid: int) -> bool:
    """Whether the process exists and has not exited."""
    if _WIN:
        h = _k32.OpenProcess(_QUERY, False, int(pid))
        if not h:
            return False
        try:
            code = wintypes.DWORD()
            if not _k32.GetExitCodeProcess(h, ctypes.byref(code)):
                return False
            return code.value == _STILL_ACTIVE
        finally:
            _k32.CloseHandle(h)
    try:
        os.kill(int(pid), 0)
    except OSError:
        return False
    return True
