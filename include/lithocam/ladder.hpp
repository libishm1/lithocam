// Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
//
// Edge weights of the planner's ladder graph (python/src/lithocam/studio/planner.py, _edge_w) in C++, without the
// (na, nb, dof) temporaries numpy builds. Same arithmetic in the same order, so the weights are bit for bit those of
// the numpy code (the squared steps summed from the first joint on, as numpy 2.x sums a short last axis; checked by
// python/tests/test_sp2_kernels.py on random layers):
//   W[a, b] = sum_j (Qb[b, j] - Qa[a, j])^2                     where max_j |Qb[b, j] - Qa[a, j]| <= max_step
//           (+ ext_weight * de * de, de = Eb[b] - Ea[a], also requiring |de| <= ext_max_step + 1e-12)
//           = +inf otherwise.
#pragma once

#include <cstddef>
#include <cstdint>

namespace lithocam {

// W: na x nb row major. Ea, Eb: nullptr when there is no external axis (both or neither).
void ladder_edge_weights(const double* Qa, std::size_t na, const double* Qb, std::size_t nb, std::size_t dof,
                         const double* Ea, const double* Eb, double max_step, double ext_max_step, double ext_weight,
                         double* W, int threads);

// One step of the ladder's forward pass (planner._solve_layers) without the weight matrix (SP3c):
//   tot[a, b] = (cost[a] + W[a, b]) + nc[b]          (the "+ nc[b]" only when nc is not nullptr)
//   arg[b]    = numpy.argmin(tot[:, b]): the first NaN when there is one, else the first minimum
//   out[b]    = tot[arg[b], b]
// W[a, b] is ladder_edge_weights' value (one shared function computes both), and the sums are taken in the order
// numpy takes them in `cost[:, None] + w` and `tot + nc[None, :]`, so out and arg are bit for bit those of the
// numpy code. Columns are independent: the result does not depend on `threads`.
void ladder_relax(const double* cost, const double* Qa, std::size_t na, const double* Qb, std::size_t nb,
                  std::size_t dof, const double* Ea, const double* Eb, const double* nc, double max_step,
                  double ext_max_step, double ext_weight, double* out, std::int64_t* arg, int threads);

}  // namespace lithocam
