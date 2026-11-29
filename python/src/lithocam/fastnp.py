# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Sort-based replacements for np.unique on 1-D integer keys (same arrays as np.unique, faster).

numpy 2.3 and later route np.unique of a 1-D integer array through a hash table and then sort the result. On the
studio environment (numpy 2.5.4, 2026-11-21) that took 3.2 s for 4.6 M int64 keys against 0.19 s for a plain sort and
a neighbour comparison, with the same output. These helpers return exactly what np.unique returns (sorted unique
values, the inverse, the counts); tests/test_speed4_host.py checks them against np.unique.
"""
from __future__ import annotations

import numpy as np


def unique(a, return_inverse: bool = False, return_counts: bool = False):
    """np.unique(a, return_inverse=..., return_counts=...) for a 1-D integer array a (flattened as np.unique does)."""
    a = np.asarray(a).ravel()
    if not return_inverse:
        s = np.sort(a)
        if not len(s):
            return (s, np.zeros(0, np.int64)) if return_counts else s
        flag = np.empty(len(s), bool)
        flag[0] = True
        np.not_equal(s[1:], s[:-1], out=flag[1:])
        u = s[flag]
        if return_counts:
            idx = np.flatnonzero(flag)
            return u, np.diff(np.r_[idx, len(s)])
        return u
    o = np.argsort(a, kind="stable")
    s = a[o]
    flag = np.empty(len(s), bool)
    if len(s):
        flag[0] = True
        np.not_equal(s[1:], s[:-1], out=flag[1:])
    u = s[flag]
    inv = np.empty(len(s), np.int64)
    inv[o] = np.cumsum(flag) - 1
    out = (u, inv)
    if return_counts:
        idx = np.flatnonzero(flag)
        out = out + (np.diff(np.r_[idx, len(s)]),)
    return out


def scatter_add(n: int, idx, vals) -> np.ndarray:
    """np.add.at(np.zeros((n,) + vals.shape[1:]), idx, vals) in float64, by one np.bincount per component. Both add
    the rows in input order to a sum that starts at +0.0, so the float64 results are the same (the test compares
    them bit for bit). idx: 1-D, every value in [0, n)."""
    vals = np.asarray(vals, float)
    idx = np.asarray(idx).reshape(-1)
    if len(idx) and (int(idx.min()) < 0 or int(idx.max()) >= n):
        raise IndexError("scatter_add: index out of range")
    flat = vals.reshape(len(vals), -1)
    out = np.empty((n, flat.shape[1]))
    for c in range(flat.shape[1]):
        out[:, c] = np.bincount(idx, weights=flat[:, c], minlength=n)
    return out.reshape((n,) + vals.shape[1:])
