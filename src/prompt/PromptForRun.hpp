#pragma once
#include "Prompt.hpp"
#include "../enum/enums.hpp"

#include <string>
#include <vector>

class ClipTokenizer;

namespace prompt {

// The positive string the text encoder gets for a run: `typed` with the
// model's quality boosters (injectBoosters: at the end, each only when the
// prompt lacks it). A prompt in blocks that needs more than one chunk gets
// BREAK between blocks (prompt_chunks::compileBlocks), so that a block is not
// cut in two where whole blocks fit; that needs the tokenizer, and without it
// (null: its files could not be read) the plain compiled string is given.
// The one compile of a run: jobbuilder::build() calls it, and the window's
// token count shows what it gives.
std::string compileForRun(const Prompt& typed, const std::vector<std::string>& boosters,
                          const ClipTokenizer* tokenizer, ModelType type);

} // namespace prompt
