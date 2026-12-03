#pragma once
#include "Prompt.hpp"

namespace PromptMerge {
    // Merge patch into base. Rules:
    //   subject  — patch overrides if set
    //   styles   — union, deduplicated (base order preserved, patch appended)
    //   tokens   — deduplicated by value; patch overrides weight on collision
    Prompt merge(const Prompt& base, const Prompt& patch);

    // Apply a REWRITE of the positive prompt (an LLM enhancement).
    //
    // `rewrite`'s subject + positive are a new version of `launch`'s (the text
    // the rewrite was made from), so they replace it rather than being added to
    // it: a union would keep the old wording next to the new one and grow on
    // every pass. What the user added to the positive meanwhile (in `current`,
    // not in `launch`) is kept, appended after the rewrite.
    //
    // The negative list is not a rewrite (the enhancer never sees the current
    // one): it is merged into `current`'s negative as in merge().
    //
    // A rewrite with no subject changes nothing in the positive: plain merge().
    Prompt mergeRewrite(const Prompt& launch, const Prompt& current, const Prompt& rewrite);
}
