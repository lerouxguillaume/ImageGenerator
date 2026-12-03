#pragma once
#include "Prompt.hpp"
#include <string>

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
    // every pass.
    //
    // What the user typed is kept, appended after the rewrite, when the rewrite
    // left it out:
    //   - tokens added while the rewrite was being made (in `current`, not in
    //     `launch`);
    //   - with `previousRewrite` (the last rewrite applied to this field, if
    //     any): tokens of `launch` that were not in it, i.e. typed since. They
    //     were sent to the model, but small models drop them (QA pass 7: "red
    //     cape", "(red cape:1.3)"). This only applies while `launch` still
    //     holds `previousRewrite`'s subject; otherwise it is a new prompt and
    //     the rewrite replaces all of it.
    // An unweighted token whose words the rewrite contains is not repeated. A
    // weighted one is never dropped: it is appended, or gives its weight to
    // the rewrite's identical token.
    //
    // The negative list is not a rewrite (the enhancer never sees the current
    // one): it is merged into `current`'s negative as in merge().
    //
    // A rewrite with no subject changes nothing in the positive: plain merge().
    Prompt mergeRewrite(const Prompt& launch, const Prompt& current, const Prompt& rewrite,
                        const Prompt* previousRewrite = nullptr);

    // True while `launch` still holds the subject of `previousRewrite`: the
    // text is the previous rewrite plus what the user typed. False for a new
    // prompt (and when there is no previous rewrite).
    bool continuesRewrite(const Prompt& launch, const Prompt* previousRewrite);

    // How two tokens are compared: trimmed, ASCII lower case.
    std::string tokenKey(const std::string& value);
}
