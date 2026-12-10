#pragma once
// The clock of the log's timings, and a duration as the log writes it. Alone in
// its header: the files that only time something need neither OpenCV nor
// ONNX Runtime for it.
#include <chrono>
#include <string>

namespace sd {

using Clock = std::chrono::steady_clock;

inline std::string fmtMs(Clock::time_point start) {
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        Clock::now() - start).count();
    return std::to_string(ms) + " ms";
}

} // namespace sd
