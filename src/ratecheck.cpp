// Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
//
// See include/lithocam/ratecheck.hpp. Line references are to python/src/lithocam/ratecheck.py.
#include "lithocam/ratecheck.hpp"

#include <cmath>
#include <limits>

namespace lithocam {
namespace {

// _acc_ratio: float(np.max(np.abs(2.0 * (dq1 / d1 - dq0 / d0) / (d0 + d1)) / amax)); NaN propagates as in np.max
double acc_ratio(const double* dq0, const double* dq1, double d0, double d1, const double* amax, std::size_t dof) {
    double best = -std::numeric_limits<double>::infinity();
    const double s = d0 + d1;
    for (std::size_t j = 0; j < dof; ++j) {
        const double v = std::abs(2.0 * (dq1[j] / d1 - dq0[j] / d0) / s) / amax[j];
        if (std::isnan(v)) return v;
        if (v > best) best = v;
    }
    return best;
}

// _one_side
double one_side(const double* dq0, const double* dq1, double d0, double d1, const double* amax, std::size_t dof,
                bool left) {
    auto ok = [&](double c) {
        return acc_ratio(dq0, dq1, left ? d0 * c : d0, left ? d1 : d1 * c, amax, dof) <= 1.0;
    };
    double lo = 1.0, hi = 1.05;
    while (!ok(hi)) {
        lo = hi;
        hi = hi * 1.5;
        if (hi > 1e9) return std::numeric_limits<double>::infinity();
    }
    for (int it = 0; it < 40; ++it) {
        const double mid = 0.5 * (lo + hi);
        if (ok(mid))
            hi = mid;
        else
            lo = mid;
    }
    return hi;
}

}  // namespace

int rate_sweeps(const double* dq, double* d, std::size_t m, std::size_t dof, const double* amax, int max_sweeps,
                bool* converged) {
    int sweeps = 0;
    bool conv = false;
    const double tol = 1.0 + 1e-9;
    const double grow = 1 + 1e-9;
    for (sweeps = 1; sweeps <= max_sweeps; ++sweeps) {
        double worst = 0.0;
        for (int pass = 0; pass < 2; ++pass) {
            const std::size_t count = m > 1 ? m - 1 : 0;
            for (std::size_t s = 0; s < count; ++s) {
                const std::size_t k = pass == 0 ? 1 + s : m - 1 - s;      // range(1, m), then range(m - 1, 0, -1)
                const double* dq0 = dq + dof * (k - 1);
                const double* dq1 = dq + dof * k;
                const double r = acc_ratio(dq0, dq1, d[k - 1], d[k], amax, dof);
                if (r <= tol) continue;
                if (r > worst) worst = r;                                // Python max(worst, r)
                const double c_both = std::sqrt(r) * grow;
                const double cost_both = (c_both - 1) * (d[k - 1] + d[k]);
                const double cl = one_side(dq0, dq1, d[k - 1], d[k], amax, dof, true);
                const double cr = one_side(dq0, dq1, d[k - 1], d[k], amax, dof, false);
                const double cost_left = (cl - 1) * d[k - 1];
                const double cost_right = (cr - 1) * d[k];
                // min(cost, key=cost.get) over the insertion order both, left, right: the first smallest wins
                int pick = 0;
                double best = cost_both;
                if (cost_left < best) pick = 1, best = cost_left;
                if (cost_right < best) pick = 2, best = cost_right;
                if (pick == 0) {
                    d[k - 1] *= c_both;
                    d[k] *= c_both;
                } else if (pick == 1) {
                    d[k - 1] *= cl;
                } else {
                    d[k] *= cr;
                }
            }
        }
        if (worst <= tol) {
            conv = true;
            break;
        }
    }
    if (!conv) sweeps = max_sweeps;     // Python's for-else leaves `sweeps` at max_sweeps
    if (converged) *converged = conv;
    return sweeps;
}

}  // namespace lithocam
