#pragma once
// What the PROMPT and REGIONS cards say of the text a run would get: the
// compiled prompt and how many tokens it is. Headless: the window shows it.
#include "Prompt.hpp"
#include "PromptTokenCount.hpp"
#include "../enum/enums.hpp"
#include "../region/RegionPlan.hpp"

#include <optional>
#include <string>
#include <vector>

class ClipTokenizer;

namespace prompt {

struct CardCounts {
    // The positive prompt as the text encoder gets it (compileForRun): the
    // model's quality boosters included, and BREAK between blocks when a
    // prompt in blocks needs several chunks. The line under the Positive
    // field, for every family.
    std::string compiled;
    // Its tokens and the chunks it is cut into. Nothing without the tokenizer
    // files: the count is then not shown.
    std::optional<prompt_tokens::Stats> prompt;
    // The REGIONS card: the longest of its texts as the text encoder gets it,
    // the prompt after it (region::textOf). Nothing without the tokenizer,
    // without a card, or when the card has no region.
    std::optional<prompt_tokens::Stats> regions;
};

// `regionCard`: the card as typed when it is on (each text is parsed and
// compiled like the prompt, weights written one way), nothing when it is off.
CardCounts cardCounts(const Prompt& dsl, const std::vector<std::string>& qualityBoosters,
                      const ClipTokenizer* tokenizer, ModelType type,
                      const std::optional<region::Card>& regionCard);

// The count in the window's words: against what the chunks hold together
// ("12 / 225 tokens"), or that the end of the prompt is not read. How many
// tokens are lost is not said: chunks end at commas, so it is not the count
// minus 225, and the figure read as a mistake (QA pass 14).
std::string countText(const prompt_tokens::Stats& stats);

// A REGIONS card with its texts as the text encoder gets them.
region::Card compiledCard(region::Card card, ModelType type);
// The same of the boxes drawn on the image.
std::vector<region::Region> compiledRegions(std::vector<region::Region> regions, ModelType type);

} // namespace prompt
