#include "PromptTokenCount.hpp"
#include "PromptChunks.hpp"
#include "WeightedPrompt.hpp"
#include "../portraits/ClipTokenizer.hpp"


namespace prompt_tokens {

int count(const ClipTokenizer& tokenizer, const std::string& compiled) {
    return prompt_chunks::plan(tokenizer, compiled).tokens;
}

Stats stats(const ClipTokenizer& tokenizer, const std::string& compiled, int maxChunks) {
    const prompt_chunks::Plan p = prompt_chunks::plan(tokenizer, compiled, maxChunks);
    return {p.tokens, static_cast<int>(p.chunks.size()), p.dropped};
}

} // namespace prompt_tokens
