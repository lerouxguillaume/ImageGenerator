#include "UpscaleFactor.hpp"

#include <algorithm>

namespace upscale {

std::vector<int> Factor::offered(const UpscalerInfo& upscaler) {
    std::vector<int> out;
    for (const int factor : {2, 4})
        if (factor <= upscaler.scale) out.push_back(factor);
    // One that does not enlarge (it cleans an image) has its own only.
    if (out.empty()) out.push_back(std::max(upscaler.scale, 1));
    return out;
}

int Factor::of(const UpscalerInfo& upscaler) const { return std::min(asked_, offered(upscaler).back()); }

bool Factor::set(int factor, const UpscalerInfo& upscaler) {
    const std::vector<int> can = offered(upscaler);
    if (std::find(can.begin(), can.end(), factor) == can.end()) return false;
    asked_ = factor;
    return true;
}

}  // namespace upscale
