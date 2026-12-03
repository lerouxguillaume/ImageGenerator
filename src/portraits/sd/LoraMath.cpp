// computeLoraDelta: matmul of LoRA up/down weights scaled to a delta tensor.
#include "SdOnnxPatcher.hpp"
#include "ParallelFor.hpp"
#include <algorithm>

namespace sd {

// Rows a thread must have for it to be worth starting: about a million
// multiplications.
static int64_t rowsPerThread(int64_t workPerRow) {
    return std::max<int64_t>(1, 1'000'000 / std::max<int64_t>(1, workPerRow));
}

std::vector<float> computeLoraDelta(const SafeTensor& up,
                                    const SafeTensor& down,
                                    float             effectiveScale) {
    const int64_t rank    = down.shape[0];
    int64_t       in_feat = 1;
    for (size_t d = 1; d < down.shape.size(); ++d) in_feat *= down.shape[d];
    const int64_t out_feat = up.shape[0];

    std::vector<float> delta(static_cast<size_t>(out_feat * in_feat), 0.0f);
    const float* upData   = up.data.data();
    const float* downData = down.data.data();

    // One output row at a time; rows are independent, so they are shared out
    // between threads (a LoCon's convolutions are hundreds of millions of
    // multiplications per layer).
    parallelFor(out_feat, rowsPerThread(rank * in_feat), [&](int64_t first, int64_t last) {
        for (int64_t o = first; o < last; ++o) {
            float* row = &delta[static_cast<size_t>(o * in_feat)];
            for (int64_t r = 0; r < rank; ++r) {
                const float u = upData[o * rank + r];
                if (u == 0.0f) continue;
                const float* d = downData + r * in_feat;
                for (int64_t i = 0; i < in_feat; ++i) row[i] += u * d[i];
            }
            for (int64_t i = 0; i < in_feat; ++i) row[i] *= effectiveScale;
        }
    });
    return delta;
}

static int64_t elementCount(const std::vector<int64_t>& shape, size_t from = 0) {
    int64_t n = 1;
    for (size_t d = from; d < shape.size(); ++d) n *= shape[d];
    return n;
}

LoraDeltaDims loraDeltaDims(const LoraLayer& layer) {
    LoraDeltaDims dims;
    const auto fail = [&](const char* why) { dims.error = why; return dims; };
    if (!layer.down || !layer.up) return fail("missing up or down");

    const SafeTensor& down = *layer.down;
    const SafeTensor& up   = *layer.up;
    // Untrusted file: never index shape[0] of an empty shape.
    if (down.shape.empty() || up.shape.empty() || down.shape[0] <= 0 || up.shape[0] <= 0)
        return fail("malformed up/down shape");
    for (const int64_t d : down.shape) if (d <= 0) return fail("malformed up/down shape");

    dims.rank    = down.shape[0];
    dims.outFeat = up.shape[0];
    const int64_t downIn = elementCount(down.shape, 1);

    if (!layer.mid) {
        // up holds out×rank and down rank×in elements, or the matmul would
        // read past the end of the buffers.
        if (static_cast<int64_t>(up.data.size())   != dims.outFeat * dims.rank
         || static_cast<int64_t>(down.data.size()) != dims.rank * downIn)
            return fail("up/down rank mismatch");
        dims.inFeat = downIn;
    } else {
        // down [b, in, 1, 1]   mid [a, b, kH, kW]   up [out, a, 1, 1]
        const SafeTensor& mid = *layer.mid;
        if (mid.shape.size() != 4 || mid.shape[0] <= 0 || mid.shape[1] != dims.rank
            || mid.shape[2] <= 0 || mid.shape[3] <= 0)
            return fail("malformed mid shape");
        const int64_t kernel = mid.shape[2] * mid.shape[3];
        if (static_cast<int64_t>(up.data.size())   != dims.outFeat * mid.shape[0]
         || static_cast<int64_t>(down.data.size()) != dims.rank * downIn
         || static_cast<int64_t>(mid.data.size())  != mid.shape[0] * dims.rank * kernel)
            return fail("up/mid/down rank mismatch");
        dims.inFeat = downIn * kernel;
    }
    dims.ok = true;
    return dims;
}

std::vector<float> computeLoraDelta(const LoraLayer& layer, float effectiveScale) {
    if (!layer.mid) return computeLoraDelta(*layer.up, *layer.down, effectiveScale);

    const SafeTensor& up   = *layer.up;
    const SafeTensor& mid  = *layer.mid;
    const SafeTensor& down = *layer.down;
    const int64_t out    = up.shape[0];
    const int64_t rankA  = mid.shape[0];           // up's side
    const int64_t rankB  = mid.shape[1];           // down's side
    const int64_t kernel = mid.shape[2] * mid.shape[3];
    const int64_t in     = static_cast<int64_t>(down.data.size()) / rankB;

    const float* upData   = up.data.data();
    const float* midData  = mid.data.data();
    const float* downData = down.data.data();

    // Per output row o:
    //   um[b, k]       = sum_a up[o, a] * mid[a, b, k]
    //   delta[o, i, k] = scale * sum_b um[b, k] * down[b, i]
    // the second one kernel position at a time into a contiguous row, then
    // spread to stride `kernel`.
    std::vector<float> delta(static_cast<size_t>(out * in * kernel), 0.0f);
    parallelFor(out, rowsPerThread(rankB * kernel * in), [&](int64_t first, int64_t last) {
        std::vector<float> um(static_cast<size_t>(rankB * kernel));
        std::vector<float> row(static_cast<size_t>(in));
        for (int64_t o = first; o < last; ++o) {
            std::fill(um.begin(), um.end(), 0.0f);
            for (int64_t a = 0; a < rankA; ++a) {
                const float u = upData[o * rankA + a];
                if (u == 0.0f) continue;
                const float* src = midData + a * rankB * kernel;
                for (int64_t n = 0; n < rankB * kernel; ++n) um[static_cast<size_t>(n)] += u * src[n];
            }
            for (int64_t k = 0; k < kernel; ++k) {
                std::fill(row.begin(), row.end(), 0.0f);
                for (int64_t b = 0; b < rankB; ++b) {
                    const float c = um[static_cast<size_t>(b * kernel + k)];
                    if (c == 0.0f) continue;
                    const float* d = downData + b * in;
                    for (int64_t i = 0; i < in; ++i) row[static_cast<size_t>(i)] += c * d[i];
                }
                float* dst = &delta[static_cast<size_t>(o * in * kernel + k)];
                for (int64_t i = 0; i < in; ++i)
                    dst[i * kernel] = row[static_cast<size_t>(i)] * effectiveScale;
            }
        }
    });
    return delta;
}

} // namespace sd
