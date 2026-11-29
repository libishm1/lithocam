// Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
//
// See include/lithocam/ladder.hpp.
#include "lithocam/ladder.hpp"

#include <cmath>
#include <limits>

#include "parallel.hpp"

namespace lithocam {

namespace {

// The weight of one edge, shared by ladder_edge_weights and ladder_relax so both give the same bits. numpy's rule
// is "+inf unless max_j |d_j| <= max_step" with a NaN max (np.max propagates NaN) giving +inf; that is the same as
// "+inf as soon as one |d_j| <= max_step is false" (false for NaN too), so the loop stops at the first joint over
// the limit (SP3c; most edges of a ladder are over it). The squares are still summed from the first joint on.
inline double edge_weight(const double* qa, const double* qb, std::size_t dof, bool ext, double ea, double eb,
                          double max_step, double ext_lim, double ext_weight) {
    const double inf = std::numeric_limits<double>::infinity();
    double acc = 0.0;
    for (std::size_t j = 0; j < dof; ++j) {
        const double d = qb[j] - qa[j];
        if (!(std::abs(d) <= max_step)) return inf;   // above the limit, or NaN
        const double sq = d * d;
        acc = j == 0 ? sq : acc + sq;         // ((s0 + s1) + s2) + ...
    }
    if (ext) {
        const double de = eb - ea;
        if (!(std::abs(de) <= ext_lim)) return inf;
        return acc + ext_weight * de * de;
    }
    return acc;
}

}  // namespace

void ladder_edge_weights(const double* Qa, std::size_t na, const double* Qb, std::size_t nb, std::size_t dof,
                         const double* Ea, const double* Eb, double max_step, double ext_max_step, double ext_weight,
                         double* W, int threads) {
    const bool ext = Ea != nullptr && Eb != nullptr;
    const double ext_lim = ext_max_step + 1e-12;
    detail::parallel_blocks(na, threads, [&](std::size_t b0, std::size_t b1, int) {
        for (std::size_t a = b0; a < b1; ++a) {
            const double* qa = Qa + dof * a;
            double* row = W + nb * a;
            for (std::size_t b = 0; b < nb; ++b)
                row[b] = edge_weight(qa, Qb + dof * b, dof, ext, ext ? Ea[a] : 0.0, ext ? Eb[b] : 0.0, max_step,
                                     ext_lim, ext_weight);
        }
    });
}

void ladder_relax(const double* cost, const double* Qa, std::size_t na, const double* Qb, std::size_t nb,
                  std::size_t dof, const double* Ea, const double* Eb, const double* nc, double max_step,
                  double ext_max_step, double ext_weight, double* out, std::int64_t* arg, int threads) {
    const bool ext = Ea != nullptr && Eb != nullptr;
    const double ext_lim = ext_max_step + 1e-12;
    detail::parallel_blocks(nb, threads, [&](std::size_t b0, std::size_t b1, int) {
        for (std::size_t b = b0; b < b1; ++b) {
            const double* qb = Qb + dof * b;
            const double eb = ext ? Eb[b] : 0.0;
            // numpy's argmin loop: start at row 0 (a NaN there is the answer), then take a row when it is not >=
            // the best so far (smaller, or NaN) and stop at the first NaN
            double best = 0.0;
            std::int64_t ib = 0;
            for (std::size_t a = 0; a < na; ++a) {
                double t = cost[a] + edge_weight(Qa + dof * a, qb, dof, ext, ext ? Ea[a] : 0.0, eb, max_step, ext_lim,
                                                 ext_weight);
                if (nc != nullptr) t = t + nc[b];
                if (a == 0) {
                    best = t;
                    if (std::isnan(t)) break;
                    continue;
                }
                if (!(t >= best)) {
                    best = t;
                    ib = static_cast<std::int64_t>(a);
                    if (std::isnan(t)) break;
                }
            }
            out[b] = best;
            arg[b] = ib;
        }
    });
}

}  // namespace lithocam
