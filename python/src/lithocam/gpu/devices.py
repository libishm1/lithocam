# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""CUDA device detection, choice and checks for the optional GPU path (no Qt; Warp only through `snapshot`).

devices()   one record per CUDA device Warp sees, with the driver and toolkit versions.
choose()    the device to use and why: LITHOCAM_GPU_DEVICE (ordinal, name part or uuid) when set, else the most total
            memory, ties by sm_count, then the lowest ordinal. An unknown override raises DeviceError (a clear text).
check()     a plain reason to refuse a device ('' = accepted): architecture not built by Warp, driver older (by major
            version) than the toolkit Warp needs, total memory under LITHOCAM_GPU_MIN_GIB (default 4; an EXAMPLE
            value, to confirm on a second machine). A refused device means the CPU path, which gives the same results.
chunk_rows() the kernel-launch chunk size from free memory (used only with LITHOCAM_GPU_CHUNK=auto).
report()    the text shown in the studio's About box, bench.md and the debug bundle. `python -m lithocam.gpu.devices`
            prints it.

Every function takes the device list as an argument (a `Snapshot`), so the tests run without a GPU on a fake list.
"""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

ENV_DEVICE = "LITHOCAM_GPU_DEVICE"
ENV_MIN_GIB = "LITHOCAM_GPU_MIN_GIB"
ENV_CHUNK = "LITHOCAM_GPU_CHUNK"
MIN_GIB = 4.0          # minimum total memory to accept (EXAMPLE value; owner decision 2026-12-04)
DEFAULT_CHUNK = 512    # samples per kernel launch today; stays the default
GIB = 2 ** 30


class DeviceError(ValueError):
    """A device request that cannot be met (an unknown LITHOCAM_GPU_DEVICE)."""


@dataclass
class Dev:
    ordinal: int
    name: str
    arch: int                    # 75 for sm_75
    sm_count: int = 0
    total_memory: int = 0        # bytes
    free_memory: int = 0         # bytes
    pci_bus_id: str = ""
    uuid: str = ""
    mempool: bool = False
    uva: bool = False

    @property
    def label(self) -> str:
        return "{} (sm_{}, {} GiB)".format(self.name, self.arch, _gib(self.total_memory))


@dataclass
class Snapshot:
    devices: List[Dev] = field(default_factory=list)
    driver: Optional[Tuple[int, int]] = None
    toolkit: Optional[Tuple[int, int]] = None
    archs: List[int] = field(default_factory=list)
    error: str = ""              # why no list could be made (warp missing, init failed)


@dataclass
class Choice:
    device: Optional[Dev]
    reason: str                  # why this device was chosen ('' when none)
    refused: str = ""            # why the CPU path runs ('' = the GPU path is on)


def _gib(n: int) -> str:
    g = n / GIB
    return "{:.0f}".format(g) if abs(g - round(g)) < 0.05 else "{:.1f}".format(g)


def _ver(v) -> Optional[Tuple[int, int]]:
    """(major, minor) from Warp's tuple, or from an int such as 12080."""
    if v is None:
        return None
    if isinstance(v, (tuple, list)) and len(v) >= 2:
        return int(v[0]), int(v[1])
    if isinstance(v, int) and v > 0:
        return v // 1000, (v % 1000) // 10
    return None


def _vtxt(v: Optional[Tuple[int, int]]) -> str:
    return "{}.{}".format(*v) if v else "unknown"


_snap: Optional[Snapshot] = None


def snapshot(refresh: bool = False) -> Snapshot:
    """What Warp reports now (cached). Never raises: a failure is in `error`."""
    global _snap
    if _snap is not None and not refresh:
        return _snap
    s = Snapshot()
    try:
        import warp as wp
        wp.config.quiet = True                  # no banner (newer Warp)
        try:
            wp.config.log_level = wp.LOG_WARNING  # no banner (Warp 1.19 has no `quiet`; the old code did this)
        except Exception:  # noqa: BLE001
            pass
        wp.init()
        s.driver = _ver(wp.get_cuda_driver_version())
        s.toolkit = _ver(wp.get_cuda_toolkit_version())
        s.archs = [int(a) for a in wp.get_cuda_supported_archs()]
        for d in wp.get_cuda_devices():
            s.devices.append(Dev(
                ordinal=int(d.ordinal), name=str(d.name), arch=int(d.arch), sm_count=int(d.sm_count),
                total_memory=int(d.total_memory), free_memory=int(d.free_memory),
                pci_bus_id=str(d.pci_bus_id or ""), uuid=str(d.uuid or ""),
                mempool=bool(d.is_mempool_supported), uva=bool(d.is_uva)))
        if not s.devices:
            s.error = "warp has no CUDA device"
    except Exception as e:  # noqa: BLE001 - ImportError, or a driver problem during init
        s.error = "warp unavailable: {}".format(e)
    _snap = s
    return s


def devices(snap: Optional[Snapshot] = None) -> List[Dev]:
    return list((snap or snapshot()).devices)


def min_gib(env: Optional[Dict[str, str]] = None) -> float:
    e = os.environ if env is None else env
    try:
        return float(e.get(ENV_MIN_GIB, "").strip() or MIN_GIB)
    except ValueError:
        return MIN_GIB


def check(dev: Dev, snap: Optional[Snapshot] = None, env: Optional[Dict[str, str]] = None) -> str:
    """'' when the device is accepted, else a plain reason."""
    s = snap or snapshot()
    if s.archs and dev.arch not in s.archs:
        return "{} is sm_{}, which this Warp build does not support (supported: {})".format(
            dev.name, dev.arch, ", ".join("sm_{}".format(a) for a in s.archs))
    if s.driver and s.toolkit and s.driver[0] < s.toolkit[0]:
        return ("the NVIDIA driver (CUDA {}) is older than the CUDA toolkit {} that Warp needs; update the driver"
                .format(_vtxt(s.driver), _vtxt(s.toolkit)))
    lo = min_gib(env)
    if dev.total_memory < lo * GIB:
        return "{} has {} GiB; the minimum is {:g} GiB".format(dev.name, _gib(dev.total_memory), lo)
    return ""


def _pick(devs: Sequence[Dev], want: str) -> Optional[Dev]:
    w = want.strip()
    if w.isdigit():
        for d in devs:
            if d.ordinal == int(w):
                return d
        return None
    lw = w.lower()
    for d in devs:
        if d.uuid and d.uuid.lower() == lw:
            return d
    hits = [d for d in devs if lw in d.name.lower() or (d.uuid and lw in d.uuid.lower())]
    return min(hits, key=lambda d: d.ordinal) if hits else None


def choose(snap: Optional[Snapshot] = None, env: Optional[Dict[str, str]] = None) -> Choice:
    """The device to use. Raises DeviceError for an unknown LITHOCAM_GPU_DEVICE. `refused` is set when the device
    fails check() (the CPU path runs, with that reason)."""
    s = snap or snapshot()
    e = os.environ if env is None else env
    if not s.devices:
        return Choice(None, "", s.error or "no CUDA device")
    want = e.get(ENV_DEVICE, "").strip()
    if want:
        d = _pick(s.devices, want)
        if d is None:
            raise DeviceError("{}={!r} matches no CUDA device (found: {})".format(
                ENV_DEVICE, want, "; ".join("{}: {}".format(x.ordinal, x.label) for x in s.devices)))
        why = "chosen by {}={}".format(ENV_DEVICE, want)
    else:
        d = sorted(s.devices, key=lambda x: (-x.total_memory, -x.sm_count, x.ordinal))[0]
        why = "only CUDA device" if len(s.devices) == 1 else "most memory of {} devices".format(len(s.devices))
    return Choice(d, why, check(d, s, e))


def chosen(snap: Optional[Snapshot] = None, env: Optional[Dict[str, str]] = None) -> Choice:
    """As choose(), but an unknown override becomes a refusal with the error text (the CPU path), never a raise."""
    try:
        return choose(snap, env)
    except DeviceError as ex:
        return Choice(None, "", str(ex))


def alias(dev: Dev) -> str:
    return "cuda:{}".format(dev.ordinal)


def chunk_rows(free_bytes: int, bytes_per_row: int, share: float = 0.25, cap: int = 65536,
               floor: int = DEFAULT_CHUNK) -> int:
    """Rows per kernel launch from free device memory: `share` of it divided by the bytes one row needs (measured once
    per kernel by the caller), at most `cap` (a launch must stay far under the 2 s Windows display watchdog), at least
    `floor`. Rounded down to a multiple of 64."""
    if bytes_per_row <= 0 or free_bytes <= 0:
        return floor
    n = int(free_bytes * share) // int(bytes_per_row)
    n = (min(cap, n) // 64) * 64
    return max(floor, n)


def chunk_setting(free_bytes: int = 0, bytes_per_row: int = 0, env: Optional[Dict[str, str]] = None) -> int:
    """The chunk size to use: 512 unless LITHOCAM_GPU_CHUNK=auto (computed) or a positive integer."""
    v = (os.environ if env is None else env).get(ENV_CHUNK, "").strip().lower()
    if v == "auto":
        return chunk_rows(free_bytes, bytes_per_row)
    if v.isdigit() and int(v) > 0:
        return int(v)
    return DEFAULT_CHUNK


def info(snap: Optional[Snapshot] = None, env: Optional[Dict[str, str]] = None) -> dict:
    """The GPU block of bench.json and the debug bundle."""
    s = snap or snapshot()
    c = chosen(s, env)
    return {"devices": [asdict(d) for d in s.devices],
            "chosen": asdict(c.device) if c.device else None,
            "choice_reason": c.reason, "cpu_path_reason": c.refused,
            "driver": _vtxt(s.driver), "toolkit": _vtxt(s.toolkit), "supported_archs": list(s.archs),
            "min_gib": min_gib(env), "error": s.error}


def status_line(snap: Optional[Snapshot] = None, env: Optional[Dict[str, str]] = None) -> str:
    """One line for the status bar: 'GPU: <name> (sm_XX, N GiB)' or 'GPU: none (CPU path: <reason>)'."""
    c = chosen(snap, env)
    if c.device is not None and not c.refused:
        return "GPU: " + c.device.label
    return "GPU: none (CPU path: {})".format(c.refused or "no CUDA device")


def report(snap: Optional[Snapshot] = None, env: Optional[Dict[str, str]] = None) -> str:
    """Plain text: every device, the chosen one, the reason, driver and toolkit."""
    s = snap or snapshot()
    c = chosen(s, env)
    out = ["GPU", "  driver CUDA {}, toolkit CUDA {}, Warp builds for {}".format(
        _vtxt(s.driver), _vtxt(s.toolkit), ", ".join("sm_{}".format(a) for a in s.archs) or "unknown")]
    if not s.devices:
        out.append("  devices: none ({})".format(s.error or "no CUDA device"))
    for d in s.devices:
        out.append("  cuda:{}  {}, {} SMs, {} GiB total, {} GiB free, mempool {}, bus {}, {}".format(
            d.ordinal, d.label, d.sm_count, _gib(d.total_memory), _gib(d.free_memory),
            "on" if d.mempool else "off", d.pci_bus_id or "?", d.uuid or "no uuid"))
    if c.device is not None:
        out.append("  chosen: cuda:{} {} ({})".format(c.device.ordinal, c.device.label, c.reason))
    out.append("  path: " + ("GPU" if c.device is not None and not c.refused else "CPU ({})".format(
        c.refused or "no CUDA device")))
    out.append("  minimum memory {:g} GiB; override with {} (ordinal, name part or uuid)".format(min_gib(env), ENV_DEVICE))
    return "\n".join(out)


def probe(timeout: float = 120.0) -> dict:
    """{"status": line, "report": text, "info": dict} from a child process, so the caller (the studio, a benchmark
    parent, a bundle) never imports Warp or opens a CUDA context. Never raises and never blocks past `timeout`: a
    failure gives the CPU-path line with the reason."""
    import json
    import subprocess
    import sys
    try:
        r = subprocess.run([sys.executable, "-m", "lithocam.gpu.devices", "--json"], capture_output=True, text=True,
                           timeout=timeout, env=dict(os.environ, PYTHONIOENCODING="utf-8"))
        for line in reversed(r.stdout.strip().splitlines()):
            if line.startswith("{"):
                return json.loads(line)
        why = (r.stderr.strip().splitlines() or ["no answer"])[-1][:200]
    except Exception as e:  # noqa: BLE001 - timeout, no interpreter, bad output
        why = "{}: {}".format(type(e).__name__, str(e)[:200])
    return {"status": "GPU: none (CPU path: {})".format(why), "report": "GPU\n  probe failed: " + why,
            "info": {"error": why}}


def main(argv: Optional[Sequence[str]] = None) -> None:
    import sys
    args = list(sys.argv[1:] if argv is None else argv)
    if "--json" in args:
        import json
        print(json.dumps({"status": status_line(), "report": report(), "info": info()}))
        return
    print(report())


if __name__ == "__main__":
    main()
