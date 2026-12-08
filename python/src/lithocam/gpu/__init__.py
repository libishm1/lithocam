# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Optional GPU kernels (NVIDIA Warp, float32). Opt-in only: the CPU code stays the reference and the default.

Kernels (each module keeps a CPU path and falls back to it):
  kinematics  batch forward kinematics and every closed-form IK branch of UR and OPW arms (studio.analytic_ik)
  zmap        Z-map stamping of linear cutter moves into the 2-D height field (src/zmap.cpp cut_move)
  sdf         capsule and rounded-cylinder cuts on the dense SDF stock (lithocam.sdfstock)
  lscm        the LSCM least-squares solve by float32 conjugate gradients on the normal equations

Switches:
  LITHOCAM_FORCE_CPU=1  forces the CPU reference everywhere (read on every call, so a test can set it).
  force_cpu=True        the same per call (every public GPU entry point takes it).
The GPU path also needs `warp-lang` (the `gpu` extra) and a CUDA device; without either every entry point runs the
CPU reference and says so in its returned info. See docs/GPU.md for the precision bounds, the 3x shipping rule and
the thermal policy.

Precision: every kernel computes in float32 (FP64 runs at a small fraction of the FP32 rate on Turing cards).
Coordinates are shifted to a local origin before the cast (the grid origin, the stock top), so the float32 unit in
the last place stays small against the cell or the tolerance. Each module states its own error bound, and the
equivalence tests (tests/test_gpu_equivalence.py) measure it against the CPU code.
"""
from __future__ import annotations

import os
from typing import Optional

ENV_FORCE_CPU = "LITHOCAM_FORCE_CPU"

_wp = None
_wp_error: Optional[str] = None
_device: Optional[str] = None


def forced_cpu(force_cpu: bool = False) -> bool:
    """True when the CPU reference must run: the API flag or LITHOCAM_FORCE_CPU (1, true, yes, on)."""
    if force_cpu:
        return True
    return os.environ.get(ENV_FORCE_CPU, "").strip().lower() in ("1", "true", "yes", "on")


def warp():
    """The imported and initialised `warp` module, or None when it is not installed or has no CUDA device."""
    global _wp, _wp_error, _device
    if _wp is not None or _wp_error is not None:
        return _wp
    try:
        from . import devices as D
        snap = D.snapshot()                       # imports and initialises warp (quiet) and lists the CUDA devices
        if snap.error:
            _wp_error = snap.error
            return None
        c = D.chosen(snap)                        # LITHOCAM_GPU_DEVICE, else the most memory; then the checks
        if c.device is None or c.refused:
            _wp_error = c.refused or "warp has no CUDA device"
            return None
        import warp as wp
        wp.config.log_level = wp.LOG_WARNING      # no per-module load lines
        _device = D.alias(c.device)
        _wp = wp
    except Exception as e:  # ImportError, or a driver problem during init
        _wp_error = "warp unavailable: {}".format(e)
    return _wp


def why_not() -> str:
    """Why the GPU path is off ('' when it is on)."""
    if forced_cpu():
        return ENV_FORCE_CPU + " is set"
    return "" if warp() is not None else (_wp_error or "warp unavailable")


def available(force_cpu: bool = False) -> bool:
    """The GPU path runs: not forced to the CPU, warp importable, a CUDA device present."""
    return not forced_cpu(force_cpu) and warp() is not None


def device() -> str:
    """The CUDA device the GPU path uses ("cuda:N"): the one lithocam.gpu.devices.choose picked, looked up on every
    use (not at import, so a module that imports this name never opens Warp). "cuda:0" when none is usable."""
    warp()
    return _device or "cuda:0"


def __getattr__(name: str):
    """DEVICE: the chosen CUDA device ("cuda:N", lithocam.gpu.devices.choose), "cuda:0" when none is usable. Looked up on
    use, so importing this package does not import Warp."""
    if name == "DEVICE":
        warp()
        return _device or "cuda:0"
    raise AttributeError("module {!r} has no attribute {!r}".format(__name__, name))
