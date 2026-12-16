#include "PromptCardCounts.hpp"
#include "PromptChunks.hpp"
#include "PromptCompiler.hpp"
#include "PromptForRun.hpp"
#include "PromptParser.hpp"

namespace prompt {

region::Card compiledCard(region::Card card, ModelType type) {
    for (std::string& text : card.texts) text = PromptCompiler::compile(PromptParser::parse(text), type);
    return card;
}

std::vector<region::Region> compiledRegions(std::vector<region::Region> regions, ModelType type) {
    for (region::Region& r : regions) r.text = PromptCompiler::compile(PromptParser::parse(r.text), type);
    return regions;
}

std::string countText(const prompt_tokens::Stats& stats) {
    const std::string n = std::to_string(stats.tokens);
    if (stats.dropped > 0) return n + " tokens: the end is not read";
    return n + " / " + std::to_string(prompt_chunks::kMaxChunks * prompt_chunks::kChunkTokens) + " tokens";
}

CardCounts cardCounts(const Prompt& dsl, const std::vector<std::string>& qualityBoosters,
                      const ClipTokenizer* tokenizer, ModelType type,
                      const std::optional<region::Card>& regionCard) {
    CardCounts counts;
    counts.compiled = compileForRun(dsl, qualityBoosters, tokenizer, type);
    if (!tokenizer) return counts;
    counts.prompt = prompt_tokens::stats(*tokenizer, counts.compiled, prompt_chunks::kMaxChunks);
    if (regionCard) {
        for (const region::Region& r : region::fromCard(compiledCard(*regionCard, type))) {
            const prompt_tokens::Stats st =
                prompt_tokens::stats(*tokenizer, region::textOf(counts.compiled, r), prompt_chunks::kMaxChunks);
            if (!counts.regions || st.tokens > counts.regions->tokens) counts.regions = st;
        }
    }
    return counts;
}

} // namespace prompt
