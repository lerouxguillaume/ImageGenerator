#pragma once
#include <string>

class ClipTokenizer;

namespace prompt_tokens {

// How many CLIP tokens a compiled prompt string is, counted the way the text
// encoder reads it (weights and <tags> removed first), without the 75-token
// cut: a longer prompt gives its real length.
int count(const ClipTokenizer& tokenizer, const std::string& compiled);

// The same count with the chunks the prompt is cut into (PromptChunks.hpp):
// how many, and how many tokens fall past the last one.
struct Stats { int tokens = 0; int chunks = 1; int dropped = 0; };
Stats stats(const ClipTokenizer& tokenizer, const std::string& compiled, int maxChunks);

} // namespace prompt_tokens
