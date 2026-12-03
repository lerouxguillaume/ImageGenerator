#pragma once
// Gaussian noise for the diffusion pipeline. Header-only and free of ONNX
// Runtime / OpenCV so the domain tests cover it.
#include <cmath>
#include <cstdint>
#include <random>

namespace sd {

// N(0,1) noise from a 64-bit seed.
//
// Replaces the C library's rand() / srand(): the seed was cut to 32 bits (seeds
// s and s + 2^32 gave the same image), and on Windows RAND_MAX is 32767, so the
// noise had 15 bits of resolution and a seed did not give the same image as on
// Linux.
//
// The engine is std::mt19937_64, whose output is fixed by the C++ standard. The
// normal transform is written out (Box-Muller, in double) instead of using
// std::normal_distribution, whose algorithm is left to each standard library:
// the same seed gives the same noise on every platform, up to the last digit
// of the math library's log / sin / cos.
class NoiseRng {
public:
    explicit NoiseRng(uint64_t seed = 0) : engine_(seed) {}

    void seed(uint64_t seed) {
        engine_.seed(seed);
        hasSpare_ = false;
    }

    float normal() {
        if (hasSpare_) {
            hasSpare_ = false;
            return spare_;
        }
        // 53-bit uniforms: u1 in (0, 1] (log(0) is never taken), u2 in [0, 1).
        constexpr double kInv2Pow53 = 1.0 / 9007199254740992.0;
        constexpr double kTwoPi     = 6.283185307179586476925286766559;
        const double u1 = (static_cast<double>(engine_() >> 11) + 1.0) * kInv2Pow53;
        const double u2 =  static_cast<double>(engine_() >> 11)        * kInv2Pow53;
        const double r  = std::sqrt(-2.0 * std::log(u1));
        const double a  = kTwoPi * u2;
        spare_    = static_cast<float>(r * std::sin(a));
        hasSpare_ = true;
        return static_cast<float>(r * std::cos(a));
    }

private:
    std::mt19937_64 engine_;
    float           spare_    = 0.0f;   // second value of the last Box-Muller pair
    bool            hasSpare_ = false;
};

// The pipeline's noise source (seedRng() / randNormal() in SdUtils.hpp).
// Generation is serialised on one thread at a time, like rand() before it.
inline NoiseRng& pipelineNoise() {
    static NoiseRng rng;
    return rng;
}

} // namespace sd
