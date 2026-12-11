#pragma once
// What the tests that run the pipeline share: the smallest run, and the pixels
// of an image, which are compared only with those of another run.
#include "RuntimeTests.hpp"

#include "sd/core/GenerationParams.hpp"
#include "sd/ort/SdPipeline.hpp"

#include <cstdint>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <stop_token>
#include <string>
#include <thread>

// A stop asked from another thread at a moment of a run (`reached` says when).
// The thread spins and does not sleep: a toy step takes about 0.1 ms, and a
// sleeping watcher woke after the run's last step once in a dozen runs. It
// can still be kept off the processor for the whole of a run of 20 ms, which
// no test can rule out, so a test tries again when the stop came too late
// (kStopAttempts) and checks the attempt in which it landed.
// The thread ends when the returned object does: declare it after the run's
// stop source, and let it end before reading what the run left.
inline constexpr int kStopAttempts = 20;
template <typename Reached>
std::jthread stopWhen(std::stop_source& stop, Reached reached) {
    return std::jthread([&stop, reached](const std::stop_token& done) {
        while (!done.stop_requested() && !reached()) std::this_thread::yield();
        stop.request_stop();
    });
}

// The smallest run there is: 256 x 256 (a 32 x 32 latent), three steps.
inline GenerationParams smallRun(std::int64_t seed) {
    GenerationParams p;
    p.width    = 256;
    p.height   = 256;
    p.numSteps = 3;
    p.seed     = seed;
    return p;
}

inline cv::Mat pixels(const fs::path& file) { return cv::imread(file.string(), cv::IMREAD_COLOR); }

inline bool samePixels(const cv::Mat& a, const cv::Mat& b) {
    return !a.empty() && a.size() == b.size() && a.type() == b.type() && cv::norm(a, b, cv::NORM_INF) == 0.0;
}

// One run of `prompt` to `out` with the model of `modelDir`; its pixels.
inline cv::Mat generate(sd::Pipeline& pipeline, const fs::path& modelDir, const std::string& prompt,
                        const GenerationParams& p, const fs::path& out) {
    pipeline.run({prompt, "", out.string(), p, modelDir.string()});
    return pixels(out);
}
// The same with the toy model.
inline cv::Mat generate(sd::Pipeline& pipeline, const Given& in, const std::string& prompt,
                        const GenerationParams& p, const fs::path& out) {
    return generate(pipeline, in.toy, prompt, p, out);
}

// What a run that throws says; empty when it does not throw.
inline std::string refusalOf(sd::Pipeline& pipeline, const fs::path& modelDir, const GenerationParams& p,
                             const fs::path& out) {
    try {
        pipeline.run({"a cat", "", out.string(), p, modelDir.string()});
    } catch (const std::exception& e) {
        return e.what();
    }
    return {};
}
