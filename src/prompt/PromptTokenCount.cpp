#include "PromptTokenCount.hpp"
#include "WeightedPrompt.hpp"
#include "../portraits/ClipTokenizer.hpp"

#include <cstddef>
#include <cstdint>

namespace prompt_tokens {

int count(const ClipTokenizer& tokenizer, const std::string& compiled) {
    constexpr int64_t kEos = 49407;
    // Long enough for the 2000 characters a prompt field accepts, six times.
    const auto ids = tokenizer.encode(WeightedPrompt::plainText(compiled), 4096);
    int n = 0;
    for (std::size_t k = 1; k < ids.size() && ids[k] != kEos; ++k) ++n;
    return n;
}

} // namespace prompt_tokens
