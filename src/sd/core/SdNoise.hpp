#pragma once
// Gaussian noise for the diffusion pipeline. Header-only and free of ONNX
// Runtime / OpenCV so the domain tests cover it.
#include <cmath>
#include <cstddef>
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

// A seed for a run the user gave none for, built from two 32-bit entropy draws.
//
// 62 bits, never negative: a negative seed means "draw one" to the pipeline,
// and the pipeline adds the batch index and fixed stream offsets (hires,
// img2img) to the seed, so the top of the int64 range is left free for those
// sums. A single 32-bit draw, as before, never gave a seed above 2^32.
inline int64_t seedFromEntropy(uint32_t hi, uint32_t lo) {
    const uint64_t bits = (static_cast<uint64_t>(hi) << 32) | lo;
    return static_cast<int64_t>(bits >> 2);
}

inline int64_t randomSeed() {
    std::random_device rd;
    const uint32_t hi = rd();
    const uint32_t lo = rd();
    return seedFromEntropy(hi, lo);
}

// What tells one image from another: FNV-1a (64 bits) of its size and pixels,
// row by row, as `rowAt(y)` gives them (`rowBytes` bytes each).
template <class RowAt>
uint64_t imageMark(int width, int height, std::size_t rowBytes, const RowAt& rowAt) {
    uint64_t   mark = 14695981039346656037ULL;
    const auto add  = [&mark](uint8_t byte) { mark = (mark ^ byte) * 1099511628211ULL; };
    for (const int side : {width, height})
        for (int shift = 0; shift < 32; shift += 8) add(static_cast<uint8_t>(static_cast<uint32_t>(side) >> shift));
    for (int y = 0; y < height; ++y) {
        const uint8_t* row = rowAt(y);
        for (std::size_t i = 0; i < rowBytes; ++i) add(row[i]);
    }
    return mark;
}

// The seed of the noise of an Edit: from the seed of the image and its source's
// mark together, the same two giving the same noise.
//
// The source is often this app's own image of the same seed (the seed locked).
// With the noise of the seed alone, the one that image was made from is added
// back to it: the UNet cannot tell the two apart, and draws a mosaic of
// coloured specks. Seen from a generation to its Edit (QA pass 4), then from an
// Edit to the Edit of its result (QA pass 43), which an offset of the seed, the
// same for every Edit, did not part.
//
// Never negative: that would ask for a random one.
inline int64_t editNoiseSeed(int64_t seed, uint64_t sourceMark) {
    // Adds a constant of its own: a mark of 0 is no plain generation's noise.
    const uint64_t sum = static_cast<uint64_t>(seed) + sourceMark + 0x85EBCA6BULL;
    return static_cast<int64_t>(sum & 0x7FFFFFFFFFFFFFFFULL);
}

} // namespace sd
