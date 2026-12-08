# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""One strict real-number check for the load and payload inputs (load_diagram, post, endeffector).

A number is a real number only: an int, a float or a numpy real scalar. A bool, a text, bytes, a bytearray, a 0-d
array (of a number or a text), None and a complex are not numbers. A number too large for a float (10**400) is
refused with its own reason, never a raw OverflowError (wiresaw fixes 7, finding 5). NaN and inf are not finite.
An array of numbers has exactly the stated shape: nested lists or tuples of real numbers, or an int or float numpy
array (or an object array of real numbers) of that shape; a flat list is never reshaped (wiresaw fixes 6, finding 3).

  is_real(v) -> bool                           the type rule above (no value check)
  real_scalar(v) -> (float | None, reason)     reason "" when v is a finite real number
  real_array(v, shape) -> (ndarray | None, reason)
"""
from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple

import numpy as np

NOT_A_NUMBER = "is not a number"
TOO_LARGE = "is too large for a float"
NOT_FINITE = "is not finite"


def is_real(v) -> bool:
    """True for an int, a float or a numpy real scalar; never a bool, a text, bytes, a bytearray, a 0-d array, None
    or a complex."""
    return isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, (bool, np.bool_))


def _float(v) -> Optional[float]:
    """float(v) of a real number; None when it is too large for a float (OverflowError, e.g. 10**400)."""
    try:
        return float(v)
    except OverflowError:
        return None


def real_scalar(v) -> Tuple[Optional[float], str]:
    """(value, "") for a finite real number; (None, reason) else: NOT_A_NUMBER, TOO_LARGE or NOT_FINITE."""
    if not is_real(v):
        return None, NOT_A_NUMBER
    f = _float(v)
    if f is None:
        return None, TOO_LARGE
    if not math.isfinite(f):
        return None, NOT_FINITE
    return f, ""


def _items(v, shape: Sequence[int]):
    """The real numbers of v in row order when v has exactly `shape`, else None."""
    if len(shape) == 0:
        return [v] if is_real(v) else None
    if isinstance(v, np.ndarray):
        if v.shape != tuple(shape):
            return None
        if v.dtype.kind in "iuf":
            return list(v.reshape(-1))
        if v.dtype == object:
            flat = list(v.reshape(-1))
            return flat if all(is_real(x) for x in flat) else None
        return None
    if not isinstance(v, (list, tuple)) or len(v) != shape[0]:
        return None
    out = []
    for r in v:
        s = _items(r, shape[1:])
        if s is None:
            return None
        out += s
    return out


def real_array(v, shape: Sequence[int]) -> Tuple[Optional[np.ndarray], str]:
    """(float array of `shape`, "") when v holds real numbers of exactly that shape, all finite; (None, reason) else:
    NOT_A_NUMBER (a wrong shape or a non-number in it), TOO_LARGE or NOT_FINITE."""
    items = _items(v, tuple(shape))
    if items is None:
        return None, NOT_A_NUMBER
    fs = [_float(x) for x in items]
    if any(f is None for f in fs):
        return None, TOO_LARGE
    a = np.array(fs, dtype=float).reshape(tuple(shape))
    if not np.all(np.isfinite(a)):
        return None, NOT_FINITE
    return a, ""
