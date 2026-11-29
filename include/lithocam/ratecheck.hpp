// Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
//
// The acceleration sweeps of the joint rate check (python/src/lithocam/ratecheck.py, slow_down step 2), in C++ with
// the same arithmetic in the same order, so the step durations come out bit for bit those of the Python loop.
//
// For the sample between steps k-1 and k (joint steps dq, durations d) the acceleration ratio is
//     r = max_j |2 (dq_k,j / d_k - dq_k-1,j / d_k-1) / (d_k-1 + d_k)| / amax_j.
// Where r > 1 + 1e-9 the cheapest of three stretches is applied: both steps by sqrt(r)(1 + 1e-9), or only the left
// or only the right step by the smallest factor found by bracketing and 40 bisections. Sweeps alternate forward and
// backward passes until no sample exceeds the limit or max_sweeps passes were made.
#pragma once

#include <cstddef>

namespace lithocam {

// d (m) is updated in place. dq: m x dof row major. Returns the number of sweeps made; *converged false when the
// limit was still exceeded after max_sweeps.
int rate_sweeps(const double* dq, double* d, std::size_t m, std::size_t dof, const double* amax, int max_sweeps,
                bool* converged);

}  // namespace lithocam
