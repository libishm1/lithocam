// Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
//
// Internal: a static, deterministic split of [0, n) over worker threads. Each worker gets one contiguous block and
// its index; the blocks depend only on n and the thread count, never on timing, so a kernel whose blocks write
// disjoint outputs gives the same bytes for every thread count. Built with LITHOCAM_OPENMP the blocks run on an
// OpenMP team instead of std::thread (the same blocks).
#pragma once

#include <algorithm>
#include <cstddef>
#include <thread>
#include <vector>

namespace lithocam::detail {

// threads <= 0: one per logical CPU. Never more threads than items.
inline int thread_count(int threads, std::size_t n) {
    int t = threads > 0 ? threads : static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
    if (static_cast<std::size_t>(t) > n) t = static_cast<int>(std::max<std::size_t>(1, n));
    return t;
}

// fn(begin, end, worker) over the blocks of [0, n).
template <class F>
void parallel_blocks(std::size_t n, int threads, F&& fn) {
    const int t = thread_count(threads, n);
    auto block = [&](int w) {
        std::size_t b = n * static_cast<std::size_t>(w) / static_cast<std::size_t>(t);
        std::size_t e = n * static_cast<std::size_t>(w + 1) / static_cast<std::size_t>(t);
        if (b < e) fn(b, e, w);
    };
    if (t <= 1) {
        block(0);
        return;
    }
#ifdef LITHOCAM_OPENMP
#pragma omp parallel for schedule(static, 1) num_threads(t)
    for (int w = 0; w < t; ++w) block(w);
#else
    std::vector<std::thread> pool;
    pool.reserve(static_cast<std::size_t>(t - 1));
    for (int w = 1; w < t; ++w) pool.emplace_back(block, w);
    block(0);
    for (auto& th : pool) th.join();
#endif
}

}  // namespace lithocam::detail
