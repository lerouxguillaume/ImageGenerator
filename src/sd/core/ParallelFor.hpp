#pragma once
#include <algorithm>
#include <cstdint>
#include <thread>
#include <vector>

namespace sd {

// Runs body(begin, end) over [0, count) split into contiguous ranges, one per
// thread, and waits for all of them. Each index is handled by exactly one
// call, so a body that only writes what belongs to its own indices gives the
// same result as a single loop. Small jobs (count < minPerThread * 2) run on
// the calling thread. `body` must not throw.
template <typename Body>
void parallelFor(int64_t count, int64_t minPerThread, Body&& body) {
    if (count <= 0) return;
    const int64_t hw      = static_cast<int64_t>(std::max(1u, std::thread::hardware_concurrency()));
    const int64_t threads = std::min(hw, count / std::max<int64_t>(1, minPerThread));
    if (threads <= 1) { body(int64_t{0}, count); return; }

    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(threads - 1));
    const int64_t chunk = (count + threads - 1) / threads;
    for (int64_t t = 1; t < threads; ++t) {
        const int64_t begin = t * chunk;
        const int64_t end   = std::min(count, begin + chunk);
        if (begin >= end) break;
        workers.emplace_back([&body, begin, end] { body(begin, end); });
    }
    body(int64_t{0}, std::min(count, chunk));
    for (std::thread& w : workers) w.join();
}

} // namespace sd
