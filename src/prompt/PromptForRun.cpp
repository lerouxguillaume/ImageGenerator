#include "PromptForRun.hpp"

#include "PromptBlocks.hpp"
#include "PromptBoosters.hpp"
#include "PromptChunks.hpp"
#include "PromptCompiler.hpp"

#include <cstddef>

namespace prompt {

std::string compileForRun(const Prompt& typed, const std::vector<std::string>& boosters,
                          const ClipTokenizer* tokenizer, ModelType type) {
    Prompt boosted = typed;
    injectBoosters(boosted, boosters);
    if (!tokenizer || !prompt_blocks::valid(typed)) return PromptCompiler::compile(boosted, type);
    const std::vector<Token> extra(boosted.positive.begin() + static_cast<std::ptrdiff_t>(typed.positive.size()),
                                   boosted.positive.end());
    return prompt_chunks::compileBlocks(*tokenizer, typed, extra, type);
}

} // namespace prompt
