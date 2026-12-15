#pragma once
// How many times Upscale enlarges: x2 or x4, x2 when the app is opened.
// Headless. An upscaler that goes less far offers less; the factor asked for
// is kept for the next one that has it.
#include "UpscalePlan.hpp"

#include <vector>

namespace upscale {

class Factor {
public:
    // Those that upscaler can give, in order; never empty.
    static std::vector<int> offered(const UpscalerInfo& upscaler);
    // The one a press uses with it.
    int of(const UpscalerInfo& upscaler) const;
    // False, and nothing changed: that upscaler does not offer it.
    bool set(int factor, const UpscalerInfo& upscaler);

private:
    int asked_ = 2;
};

}  // namespace upscale
