#pragma once
#include <string>

class ClipTokenizer;

namespace prompt_tokens {

// How many CLIP tokens a compiled prompt string is, counted the way the text
// encoder reads it (weights and <tags> removed first), without the 75-token
// cut: a longer prompt gives its real length.
int count(const ClipTokenizer& tokenizer, const std::string& compiled);

} // namespace prompt_tokens
